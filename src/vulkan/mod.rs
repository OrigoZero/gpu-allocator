#[cfg(feature = "std")]
use alloc::sync::Arc;
use alloc::{borrow::ToOwned, boxed::Box, string::ToString, vec::Vec};
use core::{fmt, marker::PhantomData};
#[cfg(feature = "std")]
use std::backtrace::Backtrace;

use ash::vk;
use log::{debug, Level};

#[cfg(feature = "visualizer")]
mod visualizer;
#[cfg(feature = "visualizer")]
pub use visualizer::AllocatorVisualizer;

use crate::{
    allocator::{
        AllocationReport, AllocationType, AllocatorReport, DedicatedBlockAllocator,
        FreeListAllocator, MemoryBlockReport, MemoryKind, SubAllocator,
    },
    ActiveBlocks, AllocationError, AllocationSizes, AllocatorDebugSettings, BlockClass,
    MemoryLocation, Result,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AllocationScheme {
    /// Perform a dedicated, driver-managed allocation for the given buffer, allowing
    /// it to perform optimizations on this type of allocation.
    DedicatedBuffer(vk::Buffer),
    /// Perform a dedicated, driver-managed allocation for the given image, allowing
    /// it to perform optimizations on this type of allocation.
    DedicatedImage(vk::Image),
    /// The memory for this resource will be allocated and managed by gpu-allocator.
    GpuAllocatorManaged,
}

#[derive(Clone, Debug)]
pub struct AllocationCreateDesc<'a> {
    /// Name of the allocation, for tracking and debugging purposes
    pub name: &'a str,
    /// Vulkan memory requirements for an allocation
    pub requirements: vk::MemoryRequirements,
    /// Location where the memory allocation should be stored
    pub location: MemoryLocation,
    /// If the resource is linear (buffer / linear texture) or a regular (tiled) texture.
    pub linear: bool,
    /// Determines how this allocation should be managed.
    pub allocation_scheme: AllocationScheme,
}

/// Wrapper type to only mark a raw pointer [`Send`] + [`Sync`] without having to
/// mark the entire [`Allocation`] as such, instead relying on the compiler to
/// auto-implement this or fail if fields are added that violate this constraint
#[derive(Clone, Copy, Debug)]
pub(crate) struct SendSyncPtr(core::ptr::NonNull<core::ffi::c_void>);
// Sending is fine because mapped_ptr does not change based on the thread we are in
unsafe impl Send for SendSyncPtr {}
// Sync is also okay because Sending &Allocation is safe: a mutable reference
// to the data in mapped_ptr is never exposed while `self` is immutably borrowed.
// In order to break safety guarantees, the user needs to `unsafe`ly dereference
// `mapped_ptr` themselves.
unsafe impl Sync for SendSyncPtr {}

pub struct AllocatorCreateDesc {
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub physical_device: vk::PhysicalDevice,
    pub debug_settings: AllocatorDebugSettings,
    pub buffer_device_address: bool,
    pub allocation_sizes: AllocationSizes,
}

/// A piece of allocated memory.
///
/// Could be contained in its own individual underlying memory object or as a sub-region
/// of a larger allocation.
///
/// # Copying data into a CPU-mapped [`Allocation`]
///
/// You'll very likely want to copy data into CPU-mapped [`Allocation`]s in order to send that data to the GPU.
/// Doing this data transfer correctly without invoking undefined behavior can be quite fraught and non-obvious<sup>[\[1\]]</sup>.
///
/// To help you do this correctly, [`Allocation`] implements [`presser::Slab`], which means you can directly
/// pass it in to many of `presser`'s [helper functions] (for example, [`copy_from_slice_to_offset`]).
///
/// In most cases, this will work perfectly. However, note that if you try to use an [`Allocation`] as a
/// [`Slab`] and it is not valid to do so (if it is not CPU-mapped or if its `size > isize::MAX`),
/// you will cause a panic. If you aren't sure about these conditions, you may use [`Allocation::try_as_mapped_slab`].
///
/// ## Example
///
/// Say we've created an [`Allocation`] called `my_allocation`, which is CPU-mapped.
/// ```ignore
/// let mut my_allocation: Allocation = my_allocator.allocate(...)?;
/// ```
///
/// And we want to fill it with some data in the form of a `my_gpu_data: Vec<MyGpuVector>`, defined as such:
///
/// ```ignore
/// // note that this is size(12) but align(16), thus we have 4 padding bytes.
/// // this would mean a `&[MyGpuVector]` is invalid to cast as a `&[u8]`, but
/// // we can still use `presser` to copy it directly in a valid manner.
/// #[repr(C, align(16))]
/// #[derive(Clone, Copy)]
/// struct MyGpuVertex {
///     x: f32,
///     y: f32,
///     z: f32,
/// }
///
/// let my_gpu_data: Vec<MyGpuData> = make_vertex_data();
/// ```
///
/// Depending on how the data we're copying will be used, the Vulkan device may have a minimum
/// alignment requirement for that data:
///
/// ```ignore
/// let min_gpu_align = my_vulkan_device_specifications.min_alignment_thing;
/// ```
///
/// Finally, we can use [`presser::copy_from_slice_to_offset_with_align`] to perform the copy,
/// simply passing `&mut my_allocation` since [`Allocation`] implements [`Slab`].
///
/// ```ignore
/// let copy_record = presser::copy_from_slice_to_offset_with_align(
///     &my_gpu_data[..], // a slice containing all elements of my_gpu_data
///     &mut my_allocation, // our Allocation
///     0, // start as close to the beginning of the allocation as possible
///     min_gpu_align, // the minimum alignment we queried previously
/// )?;
/// ```
///
/// It's important to note that the data may not have actually been copied starting at the requested
/// `start_offset` (0 in the example above) depending on the alignment of the underlying allocation
/// as well as the alignment requirements of `MyGpuVector` and the `min_gpu_align` we passed in. Thus,
/// we can query the `copy_record` for the actual starting offset:
///
/// ```ignore
/// let actual_data_start_offset = copy_record.copy_start_offset;
/// ```
///
/// ## Safety
///
/// It is technically not fully safe to use an [`Allocation`] as a [`presser::Slab`] because we can't validate that the
/// GPU is not using the data in the buffer while `self` is borrowed. However, trying
/// to validate this statically is really hard and the community has basically decided that
/// requiring `unsafe` for functions like this creates too much "unsafe-noise", ultimately making it
/// harder to debug more insidious unsafety that is unrelated to GPU-CPU sync issues.
///
/// So, as would always be the case, you must ensure the GPU
/// is not using the data in `self` for the duration that you hold the returned [`MappedAllocationSlab`].
///
/// [`Slab`]: presser::Slab
/// [`copy_from_slice_to_offset`]: presser::copy_from_slice_to_offset
/// [helper functions]: presser#functions
/// [\[1\]]: presser#motivation
#[derive(Debug)]
pub struct Allocation {
    chunk_id: Option<core::num::NonZeroU64>,
    offset: u64,
    size: u64,
    memory_block_index: usize,
    memory_type_index: usize,
    device_memory: vk::DeviceMemory,
    mapped_ptr: Option<SendSyncPtr>,
    dedicated_allocation: bool,
    memory_properties: vk::MemoryPropertyFlags,
    name: Option<Box<str>>,
}

impl Allocation {
    /// Tries to borrow the CPU-mapped memory that backs this allocation as a [`presser::Slab`], which you can then
    /// use to safely copy data into the raw, potentially-uninitialized buffer.
    /// See [the documentation of Allocation][Allocation#example] for an example of this.
    ///
    /// Returns [`None`] if `self.mapped_ptr()` is `None`, or if `self.size()` is greater than `isize::MAX` because
    /// this could lead to undefined behavior.
    ///
    /// Note that [`Allocation`] implements [`Slab`] natively, so you can actually pass this allocation as a [`Slab`]
    /// directly. However, if `self` is not actually a valid [`Slab`] (this function would return `None` as described above),
    /// then trying to use it as a [`Slab`] will panic.
    ///
    /// # Safety
    ///
    /// See the note about safety in [the documentation of Allocation][Allocation#safety]
    ///
    /// [`Slab`]: presser::Slab
    // best to be explicit where the lifetime is coming from since we're doing unsafe things
    // and relying on an inferred lifetime type in the PhantomData below
    #[allow(clippy::needless_lifetimes)]
    pub fn try_as_mapped_slab<'a>(&'a mut self) -> Option<MappedAllocationSlab<'a>> {
        let mapped_ptr = self.mapped_ptr()?.cast().as_ptr();

        if self.size > isize::MAX as _ {
            return None;
        }

        // this will always succeed since size is <= isize::MAX which is < usize::MAX
        let size = self.size as usize;

        Some(MappedAllocationSlab {
            _borrowed_alloc: PhantomData,
            mapped_ptr,
            size,
        })
    }

    pub fn chunk_id(&self) -> Option<core::num::NonZeroU64> {
        self.chunk_id
    }

    ///Returns the [`vk::MemoryPropertyFlags`] of this allocation.
    pub fn memory_properties(&self) -> vk::MemoryPropertyFlags {
        self.memory_properties
    }

    /// Returns the [`vk::DeviceMemory`] object that is backing this allocation.
    ///
    /// This memory object can be shared with multiple other allocations and shouldn't be freed or allocated from
    /// without this library, because that will lead to undefined behavior.
    ///
    /// # Safety
    /// The result of this function can safely be passed into [`ash::Device::bind_buffer_memory()`],
    /// [`ash::Device::bind_image_memory()`] etc. It is exposed for this reason.  Keep in mind to
    /// also pass [`Self::offset()`] along to those.
    ///
    /// Also, this [`Allocation`] must not be [`Allocator::free()`]d while such a created resource
    /// on this [`vk::DeviceMemory`] is still live.
    pub unsafe fn memory(&self) -> vk::DeviceMemory {
        self.device_memory
    }

    /// Returns [`true`] if this allocation is using a dedicated underlying allocation.
    pub fn is_dedicated(&self) -> bool {
        self.dedicated_allocation
    }

    /// Returns the offset of the allocation on the [`vk::DeviceMemory`].
    /// When binding the memory to a buffer or image, this offset needs to be supplied as well.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Returns the size of the allocation
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Returns a valid mapped pointer if the memory is host visible, otherwise it will return None.
    /// The pointer already points to the exact memory region of the suballocation, so no offset needs to be applied.
    pub fn mapped_ptr(&self) -> Option<core::ptr::NonNull<core::ffi::c_void>> {
        self.mapped_ptr.map(|SendSyncPtr(p)| p)
    }

    /// Returns a valid mapped slice if the memory is host visible, otherwise it will return None.
    /// The slice already references the exact memory region of the allocation, so no offset needs to be applied.
    pub fn mapped_slice(&self) -> Option<&[u8]> {
        self.mapped_ptr().map(|ptr| unsafe {
            core::slice::from_raw_parts(ptr.cast().as_ptr(), self.size as usize)
        })
    }

    /// Returns a valid mapped mutable slice if the memory is host visible, otherwise it will return None.
    /// The slice already references the exact memory region of the allocation, so no offset needs to be applied.
    pub fn mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.mapped_ptr().map(|ptr| unsafe {
            core::slice::from_raw_parts_mut(ptr.cast().as_ptr(), self.size as usize)
        })
    }

    pub fn is_null(&self) -> bool {
        self.chunk_id.is_none()
    }
}

impl Default for Allocation {
    fn default() -> Self {
        Self {
            chunk_id: None,
            offset: 0,
            size: 0,
            memory_block_index: !0,
            memory_type_index: !0,
            device_memory: vk::DeviceMemory::null(),
            mapped_ptr: None,
            memory_properties: vk::MemoryPropertyFlags::empty(),
            name: None,
            dedicated_allocation: false,
        }
    }
}

/// A wrapper struct over a borrowed [`Allocation`] that infallibly implements [`presser::Slab`].
///
/// This type should be acquired by calling [`Allocation::try_as_mapped_slab`].
pub struct MappedAllocationSlab<'a> {
    _borrowed_alloc: PhantomData<&'a mut Allocation>,
    mapped_ptr: *mut u8,
    size: usize,
}

// SAFETY: See the safety comment of Allocation::as_mapped_slab above.
unsafe impl presser::Slab for MappedAllocationSlab<'_> {
    fn base_ptr(&self) -> *const u8 {
        self.mapped_ptr
    }

    fn base_ptr_mut(&mut self) -> *mut u8 {
        self.mapped_ptr
    }

    fn size(&self) -> usize {
        self.size
    }
}

// SAFETY: See the safety comment of Allocation::as_mapped_slab above.
unsafe impl presser::Slab for Allocation {
    fn base_ptr(&self) -> *const u8 {
        self.mapped_ptr
            .expect("tried to use a non-mapped Allocation as a Slab")
            .0
            .as_ptr()
            .cast()
    }

    fn base_ptr_mut(&mut self) -> *mut u8 {
        self.mapped_ptr
            .expect("tried to use a non-mapped Allocation as a Slab")
            .0
            .as_ptr()
            .cast()
    }

    fn size(&self) -> usize {
        if self.size > isize::MAX as _ {
            panic!("tried to use an Allocation with size > isize::MAX as a Slab")
        }
        // this will always work if the above passed
        self.size as usize
    }
}

#[derive(Debug)]
pub(crate) struct MemoryBlock {
    pub(crate) device_memory: vk::DeviceMemory,
    pub(crate) size: u64,
    pub(crate) mapped_ptr: Option<SendSyncPtr>,
    pub(crate) sub_allocator: Box<dyn SubAllocator>,
    /// The allocations a shared block takes.
    pub(crate) class: BlockClass,
    /// Whether the block stays reserved as the last of its class once it
    /// empties ([`AllocationSizes::keeps_last_empty_block`]).
    pub(crate) kept_as_last: bool,
    #[cfg(feature = "visualizer")]
    pub(crate) dedicated_allocation: bool,
}

impl MemoryBlock {
    fn new(
        device: &ash::Device,
        size: u64,
        mem_type_index: usize,
        mapped: bool,
        buffer_device_address: bool,
        allocation_scheme: AllocationScheme,
        requires_personal_block: bool,
    ) -> Result<Self> {
        let device_memory = {
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(mem_type_index as u32);

            let allocation_flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(allocation_flags);
            // TODO(manon): Test this based on if the device has this feature enabled or not
            let alloc_info = if buffer_device_address {
                alloc_info.push_next(&mut flags_info)
            } else {
                alloc_info
            };

            // Flag the memory as dedicated if required.
            let mut dedicated_memory_info = vk::MemoryDedicatedAllocateInfo::default();
            let alloc_info = match allocation_scheme {
                AllocationScheme::DedicatedBuffer(buffer) => {
                    dedicated_memory_info = dedicated_memory_info.buffer(buffer);
                    alloc_info.push_next(&mut dedicated_memory_info)
                }
                AllocationScheme::DedicatedImage(image) => {
                    dedicated_memory_info = dedicated_memory_info.image(image);
                    alloc_info.push_next(&mut dedicated_memory_info)
                }
                AllocationScheme::GpuAllocatorManaged => alloc_info,
            };

            unsafe { device.allocate_memory(&alloc_info, None) }.map_err(|e| match e {
                vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => AllocationError::OutOfMemory,
                e => AllocationError::Internal(format!(
                    "Unexpected error in vkAllocateMemory: {e:?}"
                )),
            })?
        };

        let mapped_ptr = mapped
            .then(|| {
                unsafe {
                    device.map_memory(
                        device_memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                }
                .map_err(|e| {
                    unsafe { device.free_memory(device_memory, None) };
                    AllocationError::FailedToMap(e.to_string())
                })
                .and_then(|p| {
                    core::ptr::NonNull::new(p).map(SendSyncPtr).ok_or_else(|| {
                        AllocationError::FailedToMap("Returned mapped pointer is null".to_owned())
                    })
                })
            })
            .transpose()?;

        let sub_allocator: Box<dyn SubAllocator> = if allocation_scheme
            != AllocationScheme::GpuAllocatorManaged
            || requires_personal_block
        {
            Box::new(DedicatedBlockAllocator::new(size))
        } else {
            Box::new(FreeListAllocator::new(size))
        };

        Ok(Self {
            device_memory,
            size,
            mapped_ptr,
            sub_allocator,
            class: BlockClass::General,
            kept_as_last: true,
            #[cfg(feature = "visualizer")]
            dedicated_allocation: allocation_scheme != AllocationScheme::GpuAllocatorManaged,
        })
    }

    fn destroy(self, device: &ash::Device) {
        if self.mapped_ptr.is_some() {
            unsafe { device.unmap_memory(self.device_memory) };
        }

        unsafe { device.free_memory(self.device_memory, None) };
    }
}

#[derive(Debug)]
pub(crate) struct MemoryType {
    pub(crate) memory_blocks: Vec<Option<MemoryBlock>>,
    pub(crate) memory_properties: vk::MemoryPropertyFlags,
    pub(crate) memory_type_index: usize,
    pub(crate) heap_index: usize,
    pub(crate) mappable: bool,
    /// How many shared blocks of each class this memory type holds.
    pub(crate) active_blocks: ActiveBlocks,
    pub(crate) buffer_device_address: bool,
}

impl MemoryType {
    /// The kind of memory this type holds, as its properties state it.
    fn memory_kind(&self) -> MemoryKind {
        MemoryKind {
            device_local: self
                .memory_properties
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            host_visible: self
                .memory_properties
                .contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
            host_cached: self
                .memory_properties
                .contains(vk::MemoryPropertyFlags::HOST_CACHED),
        }
    }

    /// Report each block this type holds after the ones in `blocks`, and
    /// the allocations in it after the ones in `allocations`.
    fn report_blocks(
        &self,
        allocations: &mut Vec<AllocationReport>,
        blocks: &mut Vec<MemoryBlockReport>,
    ) {
        for block in self.memory_blocks.iter().flatten() {
            let first_allocation = allocations.len();
            allocations.extend(block.sub_allocator.report_allocations());
            blocks.push(MemoryBlockReport {
                size: block.size,
                allocations: first_allocation..allocations.len(),
                memory_type_index: self.memory_type_index,
                memory: self.memory_kind(),
                dedicated: !block.sub_allocator.supports_general_allocations(),
                mapped_address: block.mapped_ptr.as_ref().map(|p| p.0.as_ptr() as usize),
            });
        }
    }

    fn allocate(
        &mut self,
        device: &ash::Device,
        desc: &AllocationCreateDesc<'_>,
        granularity: u64,
        #[cfg(feature = "std")] backtrace: Arc<Backtrace>,
        allocation_sizes: &AllocationSizes,
    ) -> Result<Allocation> {
        let allocation_type = if desc.linear {
            AllocationType::Linear
        } else {
            AllocationType::NonLinear
        };

        let is_host = self
            .memory_properties
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);

        let size = desc.requirements.size;
        let alignment = desc.requirements.alignment;

        let class = allocation_sizes.block_class(is_host, size);
        let memblock_size =
            allocation_sizes.memblock_size_for(class, is_host, self.active_blocks.of(class));

        let dedicated_allocation = desc.allocation_scheme != AllocationScheme::GpuAllocatorManaged;
        let requires_personal_block = size > memblock_size;

        // Create a dedicated block for large memory allocations or allocations that require dedicated memory allocations.
        if dedicated_allocation || requires_personal_block {
            let mem_block = MemoryBlock::new(
                device,
                size,
                self.memory_type_index,
                self.mappable,
                self.buffer_device_address,
                desc.allocation_scheme,
                requires_personal_block,
            )?;

            let mut block_index = None;
            for (i, block) in self.memory_blocks.iter().enumerate() {
                if block.is_none() {
                    block_index = Some(i);
                    break;
                }
            }

            let block_index = match block_index {
                Some(i) => {
                    self.memory_blocks[i].replace(mem_block);
                    i
                }
                None => {
                    self.memory_blocks.push(Some(mem_block));
                    self.memory_blocks.len() - 1
                }
            };

            let mem_block = self.memory_blocks[block_index]
                .as_mut()
                .ok_or_else(|| AllocationError::Internal("Memory block must be Some".into()))?;

            let (offset, chunk_id) = mem_block.sub_allocator.allocate(
                size,
                alignment,
                allocation_type,
                granularity,
                desc.name,
                #[cfg(feature = "std")]
                backtrace,
            )?;

            return Ok(Allocation {
                chunk_id: Some(chunk_id),
                offset,
                size,
                memory_block_index: block_index,
                memory_type_index: self.memory_type_index,
                device_memory: mem_block.device_memory,
                mapped_ptr: mem_block.mapped_ptr,
                memory_properties: self.memory_properties,
                name: Some(desc.name.into()),
                dedicated_allocation,
            });
        }

        let mut empty_block_index = None;
        for (mem_block_i, mem_block) in self.memory_blocks.iter_mut().enumerate().rev() {
            if let Some(mem_block) = mem_block {
                if mem_block.class != class {
                    continue;
                }
                let allocation = mem_block.sub_allocator.allocate(
                    size,
                    alignment,
                    allocation_type,
                    granularity,
                    desc.name,
                    #[cfg(feature = "std")]
                    backtrace.clone(),
                );

                match allocation {
                    Ok((offset, chunk_id)) => {
                        let mapped_ptr = if let Some(SendSyncPtr(mapped_ptr)) = mem_block.mapped_ptr
                        {
                            let offset_ptr = unsafe { mapped_ptr.as_ptr().add(offset as usize) };
                            core::ptr::NonNull::new(offset_ptr).map(SendSyncPtr)
                        } else {
                            None
                        };
                        return Ok(Allocation {
                            chunk_id: Some(chunk_id),
                            offset,
                            size,
                            memory_block_index: mem_block_i,
                            memory_type_index: self.memory_type_index,
                            device_memory: mem_block.device_memory,
                            memory_properties: self.memory_properties,
                            mapped_ptr,
                            dedicated_allocation: false,
                            name: Some(desc.name.into()),
                        });
                    }
                    Err(err) => match err {
                        AllocationError::OutOfMemory => {} // Block is full, continue search.
                        _ => return Err(err),              // Unhandled error, return.
                    },
                }
            } else if empty_block_index.is_none() {
                empty_block_index = Some(mem_block_i);
            }
        }

        // The bytes allocated in this class's blocks size the block it opens.
        let live: u64 = self
            .memory_blocks
            .iter()
            .flatten()
            .filter(|mem_block| mem_block.class == class)
            .map(|mem_block| mem_block.sub_allocator.allocated())
            .sum();
        let new_block_size =
            allocation_sizes.next_memblock_size(class, is_host, self.active_blocks.of(class), live);

        let mut new_memory_block = MemoryBlock::new(
            device,
            new_block_size,
            self.memory_type_index,
            self.mappable,
            self.buffer_device_address,
            desc.allocation_scheme,
            false,
        )?;
        new_memory_block.class = class;
        new_memory_block.kept_as_last =
            allocation_sizes.keeps_last_empty_block(class, is_host, new_block_size);

        let new_block_index = if let Some(block_index) = empty_block_index {
            self.memory_blocks[block_index] = Some(new_memory_block);
            block_index
        } else {
            self.memory_blocks.push(Some(new_memory_block));
            self.memory_blocks.len() - 1
        };

        self.active_blocks.opened(class);

        let mem_block = self.memory_blocks[new_block_index]
            .as_mut()
            .ok_or_else(|| AllocationError::Internal("Memory block must be Some".into()))?;
        let allocation = mem_block.sub_allocator.allocate(
            size,
            alignment,
            allocation_type,
            granularity,
            desc.name,
            #[cfg(feature = "std")]
            backtrace,
        );
        let (offset, chunk_id) = match allocation {
            Ok(value) => value,
            Err(err) => match err {
                AllocationError::OutOfMemory => {
                    return Err(AllocationError::Internal(
                        "Allocation that must succeed failed. This is a bug in the allocator."
                            .into(),
                    ))
                }
                _ => return Err(err),
            },
        };

        let mapped_ptr = if let Some(SendSyncPtr(mapped_ptr)) = mem_block.mapped_ptr {
            let offset_ptr = unsafe { mapped_ptr.as_ptr().add(offset as usize) };
            core::ptr::NonNull::new(offset_ptr).map(SendSyncPtr)
        } else {
            None
        };

        Ok(Allocation {
            chunk_id: Some(chunk_id),
            offset,
            size,
            memory_block_index: new_block_index,
            memory_type_index: self.memory_type_index,
            device_memory: mem_block.device_memory,
            mapped_ptr,
            memory_properties: self.memory_properties,
            name: Some(desc.name.into()),
            dedicated_allocation: false,
        })
    }

    #[allow(clippy::needless_pass_by_value)]
    fn free(&mut self, allocation: Allocation, device: &ash::Device) -> Result<()> {
        let block_idx = allocation.memory_block_index;

        let mem_block = self.memory_blocks[block_idx]
            .as_mut()
            .ok_or_else(|| AllocationError::Internal("Memory block must be Some.".into()))?;

        mem_block.sub_allocator.free(allocation.chunk_id)?;

        // We only want to destroy this now-empty block if it is either a dedicated/personal
        // allocation, or a block supporting sub-allocations that is not the last one of its
        // class (ensuring there's always at least one block/allocator readily available), or
        // a small tier's last block grown past the tier's own size.
        let shared = mem_block.sub_allocator.supports_general_allocations();
        let active_of_class = self.active_blocks.of(mem_block.class);
        let is_dedicated_or_not_last_block_of_class = !shared || active_of_class > 1;
        if mem_block.sub_allocator.is_empty()
            && (is_dedicated_or_not_last_block_of_class || !mem_block.kept_as_last)
        {
            let block = self.memory_blocks[block_idx]
                .take()
                .ok_or_else(|| AllocationError::Internal("Memory block must be Some.".into()))?;

            if shared {
                self.active_blocks.closed(block.class);
            }

            block.destroy(device);
        }

        Ok(())
    }
}

/// The memory property flags an allocation for `location` looks for, in the
/// order it looks: the allocation takes the first memory type that holds
/// every flag of an entry and that its requirements permit.
///
/// A readback ([`MemoryLocation::GpuToCpu`]) takes host-cached memory before
/// uncached memory, coherent or not: the host reads uncached memory a word at
/// a time from the bus, tens of times slower than from its cache, and a device
/// that shares its memory with the host (an integrated GPU, a phone) often
/// states its cached host-visible type without `HOST_COHERENT`. An allocation
/// in a type without `HOST_COHERENT` is invalidated before the host reads what
/// the device wrote (`vkInvalidateMappedMemoryRanges`), and
/// [`Allocation::memory_properties`] states which kind it took.
pub fn memory_property_preferences(location: MemoryLocation) -> &'static [vk::MemoryPropertyFlags] {
    const fn all(flags: &[vk::MemoryPropertyFlags]) -> vk::MemoryPropertyFlags {
        let mut raw = 0;
        let mut i = 0;
        while i < flags.len() {
            raw |= flags[i].as_raw();
            i += 1;
        }
        vk::MemoryPropertyFlags::from_raw(raw)
    }
    const HOST_VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
    const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
    const CACHED: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;
    const DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const GPU_ONLY: &[vk::MemoryPropertyFlags] = &[DEVICE_LOCAL];
    const CPU_TO_GPU: &[vk::MemoryPropertyFlags] = &[
        all(&[HOST_VISIBLE, COHERENT, DEVICE_LOCAL]),
        all(&[HOST_VISIBLE, COHERENT]),
    ];
    const GPU_TO_CPU: &[vk::MemoryPropertyFlags] = &[
        all(&[HOST_VISIBLE, COHERENT, CACHED]),
        all(&[HOST_VISIBLE, CACHED]),
        all(&[HOST_VISIBLE, COHERENT]),
    ];
    const UNKNOWN: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::empty()];
    match location {
        MemoryLocation::GpuOnly => GPU_ONLY,
        MemoryLocation::CpuToGpu => CPU_TO_GPU,
        MemoryLocation::GpuToCpu => GPU_TO_CPU,
        MemoryLocation::Unknown => UNKNOWN,
    }
}

/// The index of the memory type of `memory_types` an allocation for
/// `location` takes when its requirements permit the types of
/// `memory_type_bits`: the first that holds an entry of
/// [`memory_property_preferences`], taken in order. `None` when no permitted
/// type holds any entry.
pub fn find_memory_type_index(
    memory_types: &[vk::MemoryType],
    memory_type_bits: u32,
    location: MemoryLocation,
) -> Option<u32> {
    memory_property_preferences(location)
        .iter()
        .find_map(|&flags| {
            memory_types
                .iter()
                .enumerate()
                .find(|(i, memory_type)| {
                    (1 << i) & memory_type_bits != 0 && memory_type.property_flags.contains(flags)
                })
                .map(|(i, _)| i as u32)
        })
}

/// `requirements` with its alignment and size raised to whole units of
/// `non_coherent_atom_size` when memory of `flags` is host visible and not
/// host coherent, so every flush and invalidate of the allocation, rounded
/// out to whole atoms as Vulkan asks, stays inside the allocation. `None` for
/// memory of any other kind, whose allocations take `requirements` as they
/// are.
pub fn non_coherent_requirements(
    flags: vk::MemoryPropertyFlags,
    non_coherent_atom_size: u64,
    requirements: &vk::MemoryRequirements,
) -> Option<vk::MemoryRequirements> {
    if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        || flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    {
        return None;
    }
    let atom = non_coherent_atom_size.max(1);
    Some(vk::MemoryRequirements {
        alignment: requirements.alignment.max(atom),
        size: requirements.size.div_ceil(atom) * atom,
        ..*requirements
    })
}

pub struct Allocator {
    pub(crate) memory_types: Vec<MemoryType>,
    pub(crate) memory_heaps: Vec<vk::MemoryHeap>,
    device: ash::Device,
    pub(crate) buffer_image_granularity: u64,
    /// The device's `nonCoherentAtomSize`: the unit a flush or invalidate of
    /// host-visible memory that is not host coherent covers.
    pub(crate) non_coherent_atom_size: u64,
    pub(crate) debug_settings: AllocatorDebugSettings,
    allocation_sizes: AllocationSizes,
}

impl fmt::Debug for Allocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.generate_report().fmt(f)
    }
}

impl Allocator {
    pub fn new(desc: &AllocatorCreateDesc) -> Result<Self> {
        if desc.physical_device == vk::PhysicalDevice::null() {
            return Err(AllocationError::InvalidAllocatorCreateDesc(
                "AllocatorCreateDesc field `physical_device` is null.".into(),
            ));
        }

        let mem_props = unsafe {
            desc.instance
                .get_physical_device_memory_properties(desc.physical_device)
        };

        let memory_types = &mem_props.memory_types_as_slice();
        let memory_heaps = mem_props.memory_heaps_as_slice().to_vec();

        if desc.debug_settings.log_memory_information {
            debug!("memory type count: {}", mem_props.memory_type_count);
            debug!("memory heap count: {}", mem_props.memory_heap_count);

            for (i, mem_type) in memory_types.iter().enumerate() {
                let flags = mem_type.property_flags;
                debug!(
                    "memory type[{}]: prop flags: 0x{:x}, heap[{}]",
                    i,
                    flags.as_raw(),
                    mem_type.heap_index,
                );
            }
            for (i, heap) in memory_heaps.iter().enumerate() {
                debug!(
                    "heap[{}] flags: 0x{:x}, size: {} MiB",
                    i,
                    heap.flags.as_raw(),
                    heap.size / (1024 * 1024)
                );
            }
        }

        let memory_types = memory_types
            .iter()
            .enumerate()
            .map(|(i, mem_type)| MemoryType {
                memory_blocks: Vec::default(),
                memory_properties: mem_type.property_flags,
                memory_type_index: i,
                heap_index: mem_type.heap_index as usize,
                mappable: mem_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
                active_blocks: ActiveBlocks::default(),
                buffer_device_address: desc.buffer_device_address,
            })
            .collect::<Vec<_>>();

        let physical_device_properties = unsafe {
            desc.instance
                .get_physical_device_properties(desc.physical_device)
        };

        let granularity = physical_device_properties.limits.buffer_image_granularity;

        Ok(Self {
            memory_types,
            memory_heaps,
            device: desc.device.clone(),
            buffer_image_granularity: granularity,
            non_coherent_atom_size: physical_device_properties.limits.non_coherent_atom_size,
            debug_settings: desc.debug_settings,
            allocation_sizes: desc.allocation_sizes,
        })
    }

    pub fn allocate(&mut self, desc: &AllocationCreateDesc<'_>) -> Result<Allocation> {
        let size = desc.requirements.size;
        let alignment = desc.requirements.alignment;

        #[cfg(feature = "std")]
        let backtrace = Arc::new(if self.debug_settings.store_stack_traces {
            Backtrace::force_capture()
        } else {
            Backtrace::disabled()
        });

        if self.debug_settings.log_allocations {
            debug!(
                "Allocating `{}` of {} bytes with an alignment of {}.",
                &desc.name, size, alignment
            );
            #[cfg(feature = "std")]
            if self.debug_settings.log_stack_traces {
                let backtrace = Backtrace::force_capture();
                debug!("Allocation stack trace: {backtrace}");
            }
        }

        if size == 0 || !alignment.is_power_of_two() {
            return Err(AllocationError::InvalidAllocationCreateDesc);
        }

        let memory_type_index =
            match self.find_memorytype_index_for(&desc.requirements, desc.location) {
                Some(x) => x as usize,
                None => return Err(AllocationError::NoCompatibleMemoryTypeFound),
            };
        let atom_desc;
        let desc = match self.requirements_in(memory_type_index, &desc.requirements) {
            Some(requirements) => {
                atom_desc = AllocationCreateDesc {
                    requirements,
                    ..desc.clone()
                };
                &atom_desc
            }
            None => desc,
        };
        let size = desc.requirements.size;

        //Do not try to create a block if the heap is smaller than the required size (avoids validation warnings).
        let memory_type = &mut self.memory_types[memory_type_index];
        let allocation = if size > self.memory_heaps[memory_type.heap_index].size {
            Err(AllocationError::OutOfMemory)
        } else {
            memory_type.allocate(
                &self.device,
                desc,
                self.buffer_image_granularity,
                #[cfg(feature = "std")]
                backtrace.clone(),
                &self.allocation_sizes,
            )
        };

        if desc.location == MemoryLocation::CpuToGpu {
            if allocation.is_err() {
                let mem_loc_preferred_bits =
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

                let memory_type_index_opt =
                    self.find_memorytype_index(&desc.requirements, mem_loc_preferred_bits);

                let memory_type_index = match memory_type_index_opt {
                    Some(x) => x as usize,
                    None => return Err(AllocationError::NoCompatibleMemoryTypeFound),
                };

                self.memory_types[memory_type_index].allocate(
                    &self.device,
                    desc,
                    self.buffer_image_granularity,
                    #[cfg(feature = "std")]
                    backtrace,
                    &self.allocation_sizes,
                )
            } else {
                allocation
            }
        } else {
            allocation
        }
    }

    pub fn free(&mut self, allocation: Allocation) -> Result<()> {
        if self.debug_settings.log_frees {
            let name = allocation.name.as_deref().unwrap_or("<null>");
            debug!("Freeing `{name}`.");
            #[cfg(feature = "std")]
            if self.debug_settings.log_stack_traces {
                let backtrace = Backtrace::force_capture();
                debug!("Free stack trace: {backtrace}");
            }
        }

        if allocation.is_null() {
            return Ok(());
        }

        self.memory_types[allocation.memory_type_index].free(allocation, &self.device)?;

        Ok(())
    }

    pub fn rename_allocation(&mut self, allocation: &mut Allocation, name: &str) -> Result<()> {
        allocation.name = Some(name.into());

        if allocation.is_null() {
            return Ok(());
        }

        let mem_type = &mut self.memory_types[allocation.memory_type_index];
        let mem_block = mem_type.memory_blocks[allocation.memory_block_index]
            .as_mut()
            .ok_or_else(|| AllocationError::Internal("Memory block must be Some.".into()))?;

        mem_block
            .sub_allocator
            .rename_allocation(allocation.chunk_id, name)?;

        Ok(())
    }

    pub fn report_memory_leaks(&self, log_level: Level) {
        for (mem_type_i, mem_type) in self.memory_types.iter().enumerate() {
            for (block_i, mem_block) in mem_type.memory_blocks.iter().enumerate() {
                if let Some(mem_block) = mem_block {
                    mem_block
                        .sub_allocator
                        .report_memory_leaks(log_level, mem_type_i, block_i);
                }
            }
        }
    }

    /// The first memory type `requirements` permits for `location`, taken
    /// through [`memory_property_preferences`] in order.
    fn find_memorytype_index_for(
        &self,
        requirements: &vk::MemoryRequirements,
        location: MemoryLocation,
    ) -> Option<u32> {
        memory_property_preferences(location)
            .iter()
            .find_map(|&flags| self.find_memorytype_index(requirements, flags))
    }

    /// `requirements` as an allocation in `memory_type_index` takes them
    /// ([`non_coherent_requirements`]).
    fn requirements_in(
        &self,
        memory_type_index: usize,
        requirements: &vk::MemoryRequirements,
    ) -> Option<vk::MemoryRequirements> {
        non_coherent_requirements(
            self.memory_types[memory_type_index].memory_properties,
            self.non_coherent_atom_size,
            requirements,
        )
    }

    fn find_memorytype_index(
        &self,
        memory_req: &vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        self.memory_types
            .iter()
            .find(|memory_type| {
                (1 << memory_type.memory_type_index) & memory_req.memory_type_bits != 0
                    && memory_type.memory_properties.contains(flags)
            })
            .map(|memory_type| memory_type.memory_type_index as _)
    }

    pub fn generate_report(&self) -> AllocatorReport {
        let mut allocations = vec![];
        let mut blocks = vec![];
        for memory_type in &self.memory_types {
            memory_type.report_blocks(&mut allocations, &mut blocks);
        }

        let total_allocated_bytes = allocations.iter().map(|report| report.size).sum();
        let total_capacity_bytes = blocks.iter().map(|block| block.size).sum();

        AllocatorReport {
            allocations,
            blocks,
            total_allocated_bytes,
            total_capacity_bytes,
        }
    }

    /// Current total capacity of memory blocks allocated on the device, in bytes
    pub fn capacity(&self) -> u64 {
        let mut total_capacity_bytes = 0;

        for memory_type in &self.memory_types {
            for block in memory_type.memory_blocks.iter().flatten() {
                total_capacity_bytes += block.size;
            }
        }

        total_capacity_bytes
    }
}

impl Drop for Allocator {
    fn drop(&mut self) {
        if self.debug_settings.log_leaks_on_shutdown {
            self.report_memory_leaks(Level::Warn);
        }

        // Free all remaining memory blocks
        for mem_type in self.memory_types.iter_mut() {
            for mem_block in mem_type.memory_blocks.iter_mut() {
                let block = mem_block.take();
                if let Some(block) = block {
                    block.destroy(&self.device);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        find_memory_type_index, non_coherent_requirements, MemoryBlock, MemoryLocation, MemoryType,
        SendSyncPtr,
    };
    use crate::allocator::{DedicatedBlockAllocator, FreeListAllocator};
    use crate::{ActiveBlocks, BlockClass};
    use alloc::boxed::Box;
    use ash::vk;

    const DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
    const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
    const CACHED: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;

    fn types(flags: &[vk::MemoryPropertyFlags]) -> Vec<vk::MemoryType> {
        flags
            .iter()
            .map(|&property_flags| vk::MemoryType {
                property_flags,
                heap_index: 0,
            })
            .collect()
    }

    /// A device that shares its memory with the host and states its cached
    /// host-visible type without `HOST_COHERENT` (an Intel integrated GPU, a
    /// Mali phone GPU): a readback takes the cached type.
    #[test]
    fn a_readback_takes_cached_memory_where_no_type_is_both_coherent_and_cached() {
        let shared = types(&[
            DEVICE_LOCAL | VISIBLE | COHERENT,
            DEVICE_LOCAL | VISIBLE | CACHED,
            DEVICE_LOCAL | VISIBLE | COHERENT,
            DEVICE_LOCAL | VISIBLE | CACHED,
        ]);
        assert_eq!(
            find_memory_type_index(&shared, 0b1111, MemoryLocation::GpuToCpu),
            Some(1)
        );
        assert_eq!(
            find_memory_type_index(&shared, 0b1100, MemoryLocation::GpuToCpu),
            Some(3)
        );
        assert_eq!(
            find_memory_type_index(&shared, 0b0101, MemoryLocation::GpuToCpu),
            Some(0)
        );
        assert_eq!(
            find_memory_type_index(&shared, 0b1111, MemoryLocation::CpuToGpu),
            Some(0)
        );
    }

    /// A type both coherent and cached comes before a cached one that is not
    /// coherent, and an upload keeps to coherent memory.
    #[test]
    fn a_readback_takes_coherent_cached_memory_first() {
        let discrete = types(&[
            DEVICE_LOCAL,
            VISIBLE | CACHED,
            VISIBLE | COHERENT | CACHED,
            DEVICE_LOCAL | VISIBLE | COHERENT,
            VISIBLE | COHERENT,
        ]);
        assert_eq!(
            find_memory_type_index(&discrete, 0b11111, MemoryLocation::GpuToCpu),
            Some(2)
        );
        assert_eq!(
            find_memory_type_index(&discrete, 0b11111, MemoryLocation::CpuToGpu),
            Some(3)
        );
        assert_eq!(
            find_memory_type_index(&discrete, 0b10011, MemoryLocation::CpuToGpu),
            Some(4)
        );
        assert_eq!(
            find_memory_type_index(&discrete, 0b11111, MemoryLocation::GpuOnly),
            Some(0)
        );
        assert_eq!(
            find_memory_type_index(&discrete, 0b00001, MemoryLocation::GpuToCpu),
            None
        );
    }

    /// An allocation in memory that is host visible and not host coherent
    /// takes whole atoms, aligned to an atom; every other kind takes its
    /// requirements as they are.
    #[test]
    fn non_coherent_memory_is_allocated_in_whole_atoms() {
        let requirements = vk::MemoryRequirements {
            size: 100,
            alignment: 16,
            memory_type_bits: 0b11,
        };
        let rounded = non_coherent_requirements(VISIBLE | CACHED, 64, &requirements).unwrap();
        assert_eq!(
            (rounded.size, rounded.alignment, rounded.memory_type_bits),
            (128, 64, 0b11)
        );
        let large = vk::MemoryRequirements {
            alignment: 256,
            size: 512,
            ..requirements
        };
        let kept = non_coherent_requirements(VISIBLE | CACHED, 64, &large).unwrap();
        assert_eq!((kept.size, kept.alignment), (512, 256));
        assert!(
            non_coherent_requirements(VISIBLE | COHERENT | CACHED, 64, &requirements).is_none()
        );
        assert!(non_coherent_requirements(DEVICE_LOCAL, 64, &requirements).is_none());
    }

    /// A block made from a host-visible type, which the allocator maps whole,
    /// is reported with the address it is mapped at, the kind of its memory
    /// and its type; a block one allocation has to itself is reported as
    /// dedicated; a device-local block is mapped nowhere.
    #[test]
    fn a_report_states_where_each_block_is_mapped_and_what_memory_it_holds() {
        let block = |size: u64, mapped_at: Option<usize>, dedicated: bool| MemoryBlock {
            device_memory: vk::DeviceMemory::null(),
            size,
            mapped_ptr: mapped_at
                .and_then(|at| core::ptr::NonNull::new(at as *mut core::ffi::c_void))
                .map(SendSyncPtr),
            sub_allocator: if dedicated {
                Box::new(DedicatedBlockAllocator::new(size))
            } else {
                Box::new(FreeListAllocator::new(size))
            },
            class: BlockClass::General,
            kept_as_last: false,
            #[cfg(feature = "visualizer")]
            dedicated_allocation: dedicated,
        };
        let memory_type = |index: usize,
                           memory_properties: vk::MemoryPropertyFlags,
                           blocks: Vec<Option<MemoryBlock>>| MemoryType {
            memory_blocks: blocks,
            memory_properties,
            memory_type_index: index,
            heap_index: 0,
            mappable: memory_properties.contains(VISIBLE),
            active_blocks: ActiveBlocks::default(),
            buffer_device_address: false,
        };
        let upload = memory_type(
            3,
            DEVICE_LOCAL | VISIBLE | COHERENT,
            vec![
                Some(block(4 << 20, Some(0x25a8_11a0_0000), false)),
                None,
                Some(block(48 << 20, Some(0x25b3_5d90_0000), true)),
            ],
        );
        let readback = memory_type(
            5,
            VISIBLE | COHERENT | CACHED,
            vec![Some(block(1 << 20, Some(0x7f00_0000), false))],
        );
        let device = memory_type(0, DEVICE_LOCAL, vec![Some(block(8 << 20, None, false))]);
        let (mut allocations, mut blocks) = (vec![], vec![]);
        for memory_type in [&upload, &readback, &device] {
            memory_type.report_blocks(&mut allocations, &mut blocks);
        }
        let stated: Vec<_> = blocks
            .iter()
            .map(|b| {
                (
                    b.size,
                    b.memory_type_index,
                    b.mapped_address,
                    b.dedicated,
                    (
                        b.memory.device_local,
                        b.memory.host_visible,
                        b.memory.host_cached,
                    ),
                )
            })
            .collect();
        assert_eq!(
            stated,
            vec![
                (
                    4 << 20,
                    3,
                    Some(0x25a8_11a0_0000),
                    false,
                    (true, true, false)
                ),
                (
                    48 << 20,
                    3,
                    Some(0x25b3_5d90_0000),
                    true,
                    (true, true, false)
                ),
                (1 << 20, 5, Some(0x7f00_0000), false, (false, true, true)),
                (8 << 20, 0, None, false, (true, false, false)),
            ]
        );
        assert_eq!(
            blocks.last().map(|b| b.allocations.end),
            Some(allocations.len()),
            "each block names its allocations, after the ones before it"
        );
        assert!(blocks
            .windows(2)
            .all(|pair| pair[0].allocations.end == pair[1].allocations.start));
    }
}
