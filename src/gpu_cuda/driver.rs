// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.
//
// Copyright (c) DUSK NETWORK. All rights reserved.

//! Zero-dependency dynamic CUDA Driver API wrapper (`libcuda.so.1`) via
//! `libc::dlopen`.
//!
//! Compiles embedded PTX directly on the installed NVIDIA driver (no `nvcc`,
//! no CUDA Toolkit, no `cmake`, no license server) and returns `None` cleanly
//! when no CUDA driver or GPU is present.

use core::ffi::{c_char, c_int, c_uint, c_void};
use core::ptr;
use std::ffi::{CStr, CString};
use std::sync::Mutex;

pub(crate) type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
pub(crate) type CuDevicePtr = u64;

const CUDA_SUCCESS: CuResult = 0;
/// `CUDA_ERROR_INVALID_VALUE`, also used for sizes that do not fit the API.
pub(crate) const CUDA_ERROR_INVALID_VALUE: CuResult = 1;

// CUjit_option enum values from cuda.h
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
// CUfunction_attribute enum value from cuda.h
#[cfg(test)]
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;

/// Declares the driver entry points and loads them from `libcuda`.
macro_rules! cuda_api {
    ($($(#[$meta:meta])* $field:ident = $symbol:literal: fn($($arg:ty),*);)*) => {
        struct Api {
            $($(#[$meta])* $field: unsafe extern "C" fn($($arg),*) -> CuResult,)*
        }

        impl Api {
            /// # Safety
            /// `lib` must be a handle of the CUDA driver library.
            #[cfg(unix)]
            unsafe fn load(lib: *mut c_void) -> Option<Self> {
                Some(Self {
                    // SAFETY: the signatures match `cuda.h` for each symbol.
                    $($(#[$meta])* $field: unsafe { symbol(lib, $symbol)? },)*
                })
            }
        }
    };
}

cuda_api! {
    init = c"cuInit": fn(c_uint);
    device_get_count = c"cuDeviceGetCount": fn(*mut c_int);
    device_get = c"cuDeviceGet": fn(*mut CuDevice, c_int);
    device_get_name = c"cuDeviceGetName": fn(*mut c_char, c_int, CuDevice);
    primary_ctx_retain = c"cuDevicePrimaryCtxRetain":
        fn(*mut CuContext, CuDevice);
    ctx_set_current = c"cuCtxSetCurrent": fn(CuContext);
    ctx_synchronize = c"cuCtxSynchronize": fn();
    module_load_data_ex = c"cuModuleLoadDataEx":
        fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_get_function = c"cuModuleGetFunction":
        fn(*mut CuFunction, CuModule, *const c_char);
    #[cfg(test)]
    func_get_attribute = c"cuFuncGetAttribute":
        fn(*mut c_int, c_int, CuFunction);
    mem_get_info = c"cuMemGetInfo_v2": fn(*mut usize, *mut usize);
    mem_alloc = c"cuMemAlloc_v2": fn(*mut CuDevicePtr, usize);
    mem_free = c"cuMemFree_v2": fn(CuDevicePtr);
    mem_alloc_host = c"cuMemAllocHost_v2": fn(*mut *mut c_void, usize);
    mem_free_host = c"cuMemFreeHost": fn(*mut c_void);
    memcpy_htod_async = c"cuMemcpyHtoDAsync_v2":
        fn(CuDevicePtr, *const c_void, usize, CuStream);
    memcpy_dtoh_async = c"cuMemcpyDtoHAsync_v2":
        fn(*mut c_void, CuDevicePtr, usize, CuStream);
    memset_d8_async = c"cuMemsetD8Async":
        fn(CuDevicePtr, u8, usize, CuStream);
    launch_kernel = c"cuLaunchKernel":
        fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
           CuStream, *mut *mut c_void, *mut *mut c_void);
    stream_create = c"cuStreamCreate": fn(*mut CuStream, c_uint);
    stream_synchronize = c"cuStreamSynchronize": fn(CuStream);
    #[cfg(test)]
    stream_query = c"cuStreamQuery": fn(CuStream);
    event_create = c"cuEventCreate": fn(*mut CuEvent, c_uint);
    event_record = c"cuEventRecord": fn(CuEvent, CuStream);
    event_elapsed_time = c"cuEventElapsedTime":
        fn(*mut f32, CuEvent, CuEvent);
    event_destroy = c"cuEventDestroy_v2": fn(CuEvent);
}

/// # Safety
/// `lib` must be a valid library handle and `T` the exported signature.
#[cfg(unix)]
unsafe fn symbol<T: Copy>(lib: *mut c_void, name: &CStr) -> Option<T> {
    const { assert!(size_of::<T>() == size_of::<*mut c_void>()) };
    // SAFETY: valid library handle and NUL-terminated symbol name.
    let sym = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if sym.is_null() {
        return None;
    }
    // SAFETY: a non-null symbol, which the caller declares to be a `T`.
    Some(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&sym) })
}

/// Whether to print errors that make callers use the CPU.
pub(crate) fn verbose() -> bool {
    cfg!(test) || std::env::var_os("PLONK_GPU_PROFILE").is_some()
}

fn check(rc: CuResult) -> Result<(), CuResult> {
    if rc == CUDA_SUCCESS { Ok(()) } else { Err(rc) }
}

pub(crate) struct CudaDriver {
    api: Api,
    ctx: CuContext,
}

// SAFETY: the driver API is thread-safe. `ctx` is a primary context, which
// every thread may bind.
unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    #[cfg(unix)]
    pub(crate) fn load() -> Option<Self> {
        let lib = [
            c"libcuda.so.1",
            c"/usr/lib/wsl/lib/libcuda.so.1",
            c"/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            c"libcuda.so",
        ]
        .into_iter()
        // SAFETY: NUL-terminated library names.
        .map(|name| unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) })
        .find(|lib| !lib.is_null())?;
        // SAFETY: `lib` is the CUDA driver library.
        let api = unsafe { Api::load(lib)? };

        // SAFETY: out-pointers are valid, and `dev` and `ctx` are only used
        // after the call that sets them succeeded.
        unsafe {
            check((api.init)(0)).ok()?;
            let mut count = 0;
            check((api.device_get_count)(&mut count)).ok()?;
            let ordinal: c_int = match std::env::var("PLONK_CUDA_DEVICE") {
                Ok(index) => index.parse().ok()?,
                Err(_) => 0,
            };
            if !(0..count).contains(&ordinal) {
                return None;
            }
            let mut dev = 0;
            check((api.device_get)(&mut dev, ordinal)).ok()?;

            let mut name = [0u8; 128];
            check((api.device_get_name)(
                name.as_mut_ptr().cast(),
                name.len() as c_int - 1,
                dev,
            ))
            .ok()?;
            if verbose() {
                let name = CStr::from_bytes_until_nul(&name).ok()?;
                eprintln!("[gpu] {}", name.to_string_lossy());
            }

            let mut ctx = ptr::null_mut();
            check((api.primary_ctx_retain)(&mut ctx, dev)).ok()?;
            check((api.ctx_set_current)(ctx)).ok()?;
            Some(Self { api, ctx })
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn load() -> Option<Self> {
        None
    }

    /// Makes the GPU context current on this thread. Every other call needs
    /// it.
    pub(crate) fn bind_ctx(&self) -> Result<(), CuResult> {
        // SAFETY: `ctx` is a retained primary context.
        check(unsafe { (self.api.ctx_set_current)(self.ctx) })
    }

    /// Blocks until the device has finished all launched work.
    fn synchronize(&self) -> Result<(), CuResult> {
        // SAFETY: no arguments.
        check(unsafe { (self.api.ctx_synchronize)() })
    }

    pub(crate) fn load_ptx(&self, ptx: &str) -> Result<Module<'_>, CuResult> {
        self.bind_ctx()?;
        let ptx = CString::new(ptx).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
        let mut log = vec![0u8; 8192];
        let mut options =
            [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut values: [*mut c_void; 2] =
            [log.as_mut_ptr().cast(), (log.len() - 1) as *mut c_void];
        let mut raw = ptr::null_mut();
        // SAFETY: NUL-terminated PTX and option arrays of equal length. The
        // log buffer outlives the call.
        check(unsafe {
            (self.api.module_load_data_ex)(
                &mut raw,
                ptx.as_ptr().cast(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        })
        .inspect_err(|_| {
            if verbose() {
                let log = CStr::from_bytes_until_nul(&log).unwrap_or_default();
                eprintln!("[gpu] {}", log.to_string_lossy());
            }
        })?;
        Ok(Module { drv: self, raw })
    }

    /// Bytes of device memory that are not in use.
    pub(crate) fn free_memory(&self) -> Result<usize, CuResult> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: valid out-pointers.
        check(unsafe { (self.api.mem_get_info)(&mut free, &mut total) })?;
        Ok(free)
    }

    fn alloc(&self, bytes: usize) -> Result<CuDevicePtr, CuResult> {
        let mut ptr = 0;
        // SAFETY: valid out-pointer.
        check(unsafe { (self.api.mem_alloc)(&mut ptr, bytes.max(16)) })?;
        Ok(ptr)
    }

    /// Waits for all launched work, which may still use `ptr`, and frees it.
    fn free(&self, ptr: CuDevicePtr) {
        let _ = self.bind_ctx();
        let _ = self.synchronize();
        // SAFETY: the owner allocated `ptr` with `alloc` and drops it here.
        let _ = unsafe { (self.api.mem_free)(ptr) };
    }
}

/// A JIT-compiled PTX module. The driver keeps it for the process lifetime.
pub(crate) struct Module<'a> {
    drv: &'a CudaDriver,
    raw: CuModule,
}

// SAFETY: an immutable handle that lives as long as the process.
unsafe impl Send for Module<'_> {}
unsafe impl Sync for Module<'_> {}

impl Module<'_> {
    /// Looks up a kernel that is launched with `block` threads per block.
    pub(crate) fn kernel(
        &self,
        name: &'static CStr,
        block: u32,
    ) -> Result<Kernel, CuResult> {
        let mut raw = ptr::null_mut();
        // SAFETY: loaded module and NUL-terminated name.
        check(unsafe {
            (self.drv.api.module_get_function)(
                &mut raw,
                self.raw,
                name.as_ptr(),
            )
        })?;
        Ok(Kernel { raw, name, block })
    }

    /// Bytes of stack memory that each thread of `kernel` uses.
    #[cfg(test)]
    pub(crate) fn local_bytes(&self, kernel: &Kernel) -> c_int {
        let mut bytes = -1;
        // SAFETY: valid out-pointer and function handle.
        let rc = unsafe {
            (self.drv.api.func_get_attribute)(
                &mut bytes,
                CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                kernel.raw,
            )
        };
        assert_eq!(rc, CUDA_SUCCESS);
        bytes
    }
}

/// A kernel with its fixed block size.
#[derive(Clone, Copy)]
pub(crate) struct Kernel {
    raw: CuFunction,
    pub(crate) name: &'static CStr,
    block: u32,
}

// SAFETY: an immutable handle that lives as long as the process.
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

/// A kernel parameter.
#[derive(Clone, Copy)]
pub(crate) enum Arg {
    U64(u64),
    U32(u32),
}

impl From<&CudaBuf> for Arg {
    fn from(buf: &CudaBuf) -> Self {
        Self::U64(buf.ptr)
    }
}

/// Fails where a length does not fit the 32-bit indices of the kernels.
impl TryFrom<usize> for Arg {
    type Error = CuResult;

    fn try_from(len: usize) -> Result<Self, CuResult> {
        u32::try_from(len)
            .map(Self::U32)
            .map_err(|_| CUDA_ERROR_INVALID_VALUE)
    }
}

/// A launched kernel, and the events before and after it.
type KernelRun = (&'static CStr, CuEvent, CuEvent);

/// An in-order queue of device work.
pub(crate) struct Stream {
    drv: &'static CudaDriver,
    raw: CuStream,
    /// Kernel times, if `PLONK_GPU_PROFILE` is set.
    profile: Option<Mutex<Vec<KernelRun>>>,
}

// SAFETY: driver handles are not tied to a thread, and the driver serializes
// calls on them.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Creates a stream that the process keeps.
    pub(crate) fn new(drv: &'static CudaDriver) -> Result<Self, CuResult> {
        let mut raw = ptr::null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { (drv.api.stream_create)(&mut raw, 0) })?;
        let profile = std::env::var_os("PLONK_GPU_PROFILE")
            .map(|_| Mutex::new(Vec::new()));
        Ok(Self { drv, raw, profile })
    }

    pub(crate) fn driver(&self) -> &'static CudaDriver {
        self.drv
    }

    /// Launches `threads` threads, rounded up to whole blocks.
    ///
    /// # Safety
    /// `args` must match the kernel's parameters, and the kernel must stay
    /// within the buffers they name. Those buffers must live until the stream
    /// is synchronized.
    pub(crate) unsafe fn launch(
        &self,
        kernel: Kernel,
        threads: usize,
        args: &[Arg],
    ) -> Result<(), CuResult> {
        let blocks = u32::try_from(threads.div_ceil(kernel.block as usize))
            .map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
        if blocks == 0 {
            return Ok(());
        }
        const MAX_ARGS: usize = 16;
        let mut params = [ptr::null_mut(); MAX_ARGS];
        for (param, arg) in params[..args.len()].iter_mut().zip(args) {
            // The driver only reads parameters.
            *param = match arg {
                Arg::U64(value) => (&raw const *value).cast_mut().cast(),
                Arg::U32(value) => (&raw const *value).cast_mut().cast(),
            };
        }
        let start = self.record_profile_event()?;
        // SAFETY: `params` points at `args`, which the driver copies during
        // the call and which match the kernel according to the caller.
        let launch_res = check(unsafe {
            (self.drv.api.launch_kernel)(
                kernel.raw,
                blocks,
                1,
                1,
                kernel.block,
                1,
                1,
                0,
                self.raw,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        });
        if let Err(err) = launch_res {
            if let Some(start) = start {
                // SAFETY: `start` was created by `record_profile_event`.
                unsafe { (self.drv.api.event_destroy)(start) };
            }
            return Err(err);
        }
        let end = match self.record_profile_event() {
            Ok(end) => end,
            Err(err) => {
                if let Some(start) = start {
                    // SAFETY: `start` was created by `record_profile_event`.
                    unsafe { (self.drv.api.event_destroy)(start) };
                }
                return Err(err);
            }
        };
        if let (Some(profile), Some(start), Some(end)) =
            (&self.profile, start, end)
        {
            profile.lock().unwrap().push((kernel.name, start, end));
        }
        Ok(())
    }

    fn record_profile_event(&self) -> Result<Option<CuEvent>, CuResult> {
        if self.profile.is_none() {
            return Ok(None);
        }
        let mut event = ptr::null_mut();
        // SAFETY: valid out-pointer, then the event it was set to.
        unsafe {
            check((self.drv.api.event_create)(&mut event, 0))?;
            if let Err(err) =
                check((self.drv.api.event_record)(event, self.raw))
            {
                (self.drv.api.event_destroy)(event);
                return Err(err);
            }
        }
        Ok(Some(event))
    }

    /// Destroys any pending profile events without printing them.
    pub(crate) fn discard_profile(&self) {
        let Some(profile) = &self.profile else { return };
        let _ = self.synchronize();
        for (_, start, end) in profile
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drain(..)
        {
            // SAFETY: both events were created by `record_profile_event`.
            unsafe {
                (self.drv.api.event_destroy)(start);
                (self.drv.api.event_destroy)(end);
            }
        }
    }

    /// Prints and clears the kernel times since the last call.
    pub(crate) fn report_profile(&self, title: &str) {
        let Some(profile) = &self.profile else { return };
        if self.synchronize().is_err() {
            return;
        }
        let mut kernels: Vec<(&CStr, u32, f32)> = Vec::new();
        for (name, start, end) in profile.lock().unwrap().drain(..) {
            let mut ms = 0.0;
            // SAFETY: both events are recorded and complete.
            unsafe {
                (self.drv.api.event_elapsed_time)(&mut ms, start, end);
                (self.drv.api.event_destroy)(start);
                (self.drv.api.event_destroy)(end);
            }
            match kernels.iter_mut().find(|(known, ..)| *known == name) {
                Some((_, count, total)) => {
                    *count += 1;
                    *total += ms;
                }
                None => kernels.push((name, 1, ms)),
            }
        }
        for (name, count, ms) in kernels {
            eprintln!(
                "[gpu] {title:<10} {:<28} x{count:<3} {ms:>8.3} ms",
                name.to_string_lossy(),
            );
        }
    }

    /// Queues a copy from host to device.
    ///
    /// # Safety
    /// `dst` must have room for `src`, and `src` must neither change nor be
    /// freed until the stream is synchronized.
    pub(crate) unsafe fn upload<T: Copy>(
        &self,
        dst: CuDevicePtr,
        src: &[T],
    ) -> Result<(), CuResult> {
        if size_of_val(src) == 0 {
            return Ok(());
        }
        // SAFETY: `src` is readable for its size, the rest is the caller's.
        check(unsafe {
            (self.drv.api.memcpy_htod_async)(
                dst,
                src.as_ptr().cast(),
                size_of_val(src),
                self.raw,
            )
        })
    }

    /// Copies from host to device and waits for the stream.
    pub(crate) fn upload_and_wait<T: Copy>(
        &self,
        dst: &CudaBuf,
        src: &[T],
    ) -> Result<(), CuResult> {
        if dst.bytes < size_of_val(src) {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        // SAFETY: `dst` has room, and `src` is borrowed until the copy ends.
        unsafe { self.upload(dst.ptr, src) }?;
        self.synchronize()
    }

    /// Queues a copy from device to host.
    ///
    /// # Safety
    /// `src` must be the address of enough values for `dst`, and every bit
    /// pattern the kernels write must be a valid `T`. `dst` must neither be
    /// used nor be freed until the stream is synchronized.
    pub(crate) unsafe fn queue_download<T: Copy>(
        &self,
        dst: &mut [T],
        src: CuDevicePtr,
    ) -> Result<(), CuResult> {
        if size_of_val(dst) == 0 {
            return Ok(());
        }
        // SAFETY: `dst` is writable for its size, the rest is the caller's.
        check(unsafe {
            (self.drv.api.memcpy_dtoh_async)(
                dst.as_mut_ptr().cast(),
                src,
                size_of_val(dst),
                self.raw,
            )
        })
    }

    /// Copies from device to host and waits for the stream.
    ///
    /// # Safety
    /// Every bit pattern the kernels write must be a valid `T`.
    pub(crate) unsafe fn download<T: Copy>(
        &self,
        dst: &mut [T],
        src: &CudaBuf,
    ) -> Result<(), CuResult> {
        if src.bytes < size_of_val(dst) {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        // SAFETY: `src` is large enough, and `dst` stays borrowed until
        // `synchronize` returns.
        let queued = unsafe { self.queue_download(dst, src.ptr) };
        self.synchronize().and(queued)
    }

    /// Queues zeroing a range of values of `T` in `dst`.
    pub(crate) fn zero<T>(
        &self,
        dst: &CudaBuf,
        range: core::ops::Range<usize>,
    ) -> Result<(), CuResult> {
        if dst.len::<T>() < range.end {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        // SAFETY: the range lies in `dst`, and freeing `dst` waits.
        check(unsafe {
            (self.drv.api.memset_d8_async)(
                dst.at::<T>(range.start),
                0,
                range.len() * size_of::<T>(),
                self.raw,
            )
        })
    }

    /// Blocks until the stream has finished its queued work.
    pub(crate) fn synchronize(&self) -> Result<(), CuResult> {
        // SAFETY: live stream handle.
        check(unsafe { (self.drv.api.stream_synchronize)(self.raw) })
    }

    /// Whether the stream has finished its queued work.
    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        self.drv.bind_ctx().unwrap();
        // SAFETY: live stream handle.
        unsafe { (self.drv.api.stream_query)(self.raw) == CUDA_SUCCESS }
    }
}

/// Synchronizes a stream when dropped.
///
/// Hold one from the first queued operation on: if a later step fails or
/// overlapped host code unwinds, the queued work must stop using its device
/// and host buffers before the locals and lock guards declared earlier release
/// them.
pub(crate) struct SyncOnDrop<'a> {
    stream: &'a Stream,
    discard_profile: bool,
}

impl<'a> SyncOnDrop<'a> {
    pub(crate) fn new(stream: &'a Stream) -> Self {
        Self {
            stream,
            discard_profile: true,
        }
    }

    /// Synchronizes the stream on the normal completion path, leaving profile
    /// events intact for the caller's [`Stream::report_profile`] call.
    pub(crate) fn finish(mut self) {
        self.discard_profile = false;
    }
}

impl Drop for SyncOnDrop<'_> {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        if self.discard_profile {
            self.stream.discard_profile();
        }
    }
}

/// Device memory.
pub(crate) struct CudaBuf {
    drv: &'static CudaDriver,
    pub(crate) ptr: CuDevicePtr,
    bytes: usize,
}

impl CudaBuf {
    pub(crate) fn alloc(
        drv: &'static CudaDriver,
        bytes: usize,
    ) -> Result<Self, CuResult> {
        let ptr = drv.alloc(bytes)?;
        Ok(Self { drv, ptr, bytes })
    }

    /// Grows to at least `count` values of `T`. Growing drops the contents.
    pub(crate) fn ensure<T>(&mut self, count: usize) -> Result<(), CuResult> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or(CUDA_ERROR_INVALID_VALUE)?;
        if self.bytes < bytes {
            *self = Self::alloc(self.drv, bytes)?;
        }
        Ok(())
    }

    /// Number of values of `T` that fit.
    pub(crate) fn len<T>(&self) -> usize {
        self.bytes / size_of::<T>()
    }

    /// Address of element `index` in a buffer of `T`.
    pub(crate) fn at<T>(&self, index: usize) -> CuDevicePtr {
        let offset = index * size_of::<T>();
        debug_assert!(offset <= self.bytes);
        self.ptr + offset as u64
    }
}

impl Drop for CudaBuf {
    fn drop(&mut self) {
        self.drv.free(self.ptr);
    }
}

/// Reusable host buffer in page-locked memory, which the device copies at full
/// speed and without blocking the host. Falls back to heap memory.
pub(crate) struct CudaHostBuf<T: Copy + Default> {
    drv: &'static CudaDriver,
    pinned: *mut T,
    pinned_len: usize,
    fallback: Vec<T>,
}

// SAFETY: `CudaHostBuf` uniquely owns its allocation.
unsafe impl<T: Copy + Default + Send> Send for CudaHostBuf<T> {}

impl<T: Copy + Default> CudaHostBuf<T> {
    pub(crate) fn new(drv: &'static CudaDriver) -> Self {
        Self {
            drv,
            pinned: ptr::null_mut(),
            pinned_len: 0,
            fallback: Vec::new(),
        }
    }

    /// Returns `len` initialized values with unspecified contents.
    pub(crate) fn ensure_len(&mut self, len: usize) -> &mut [T] {
        if self.pinned_len < len && !self.grow_pinned(len) {
            if self.fallback.len() < len {
                self.fallback.resize(len, T::default());
            }
            return &mut self.fallback[..len];
        }
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `pinned` holds `pinned_len >= len` initialized values.
        unsafe { core::slice::from_raw_parts_mut(self.pinned, len) }
    }

    /// Returns the disjoint tail `[start..len]` without reallocating or
    /// forming a mutable reference over `[0..start]`, which may be read
    /// concurrently by an asynchronous device upload.
    ///
    /// # Safety
    /// `ensure_len(len)` must have completed before any active transfer on
    /// this buffer, `start <= len`, and no active transfer or reference may
    /// overlap `[start..len]`.
    pub(crate) unsafe fn tail_mut(
        &mut self,
        start: usize,
        len: usize,
    ) -> &mut [T] {
        debug_assert!(start <= len);
        if start == len {
            return &mut [];
        }
        if self.pinned_len >= len {
            // SAFETY: caller guarantees `[start..len]` is within the
            // initialized pinned allocation and disjoint from active transfers.
            return unsafe {
                core::slice::from_raw_parts_mut(
                    self.pinned.add(start),
                    len - start,
                )
            };
        }
        debug_assert!(self.fallback.len() >= len);
        // SAFETY: caller guarantees `[start..len]` is within the initialized
        // fallback allocation and disjoint from active transfers.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.fallback.as_mut_ptr().add(start),
                len - start,
            )
        }
    }

    fn grow_pinned(&mut self, len: usize) -> bool {
        const { assert!(align_of::<T>() <= 64) };
        let Some(bytes) = len
            .checked_mul(size_of::<T>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
        else {
            return false;
        };
        let mut raw = ptr::null_mut();
        // SAFETY: valid out-pointer.
        let rc = unsafe { (self.drv.api.mem_alloc_host)(&mut raw, bytes) };
        if rc != CUDA_SUCCESS || raw.is_null() {
            return false;
        }
        self.free_pinned();
        self.pinned = raw.cast();
        // The memory is uninitialized, so every slot needs a value before a
        // reference to it may exist.
        for i in 0..len {
            // SAFETY: page-aligned memory for `len` values.
            unsafe { self.pinned.add(i).write(T::default()) };
        }
        self.pinned_len = len;
        self.fallback = Vec::new();
        true
    }

    fn free_pinned(&mut self) {
        if !self.pinned.is_null() {
            let _ = self.drv.bind_ctx();
            let _ = self.drv.synchronize();
            // SAFETY: allocated by `cuMemAllocHost_v2`, no longer used by the
            // device, and `&mut self` proves that no slice of it is left.
            let _ = unsafe { (self.drv.api.mem_free_host)(self.pinned.cast()) };
            self.pinned = ptr::null_mut();
            self.pinned_len = 0;
        }
    }
}

impl<T: Copy + Default> Drop for CudaHostBuf<T> {
    fn drop(&mut self) {
        self.free_pinned();
    }
}
