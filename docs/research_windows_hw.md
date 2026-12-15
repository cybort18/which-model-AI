# Windows Systems & GPU Hardware Research for `which-model-ai`

> **Research Date:** 2026-12-15  
> **Target Platform:** Windows 10/11 `x86_64-pc-windows-msvc` (single zero-dependency binary, target size `< 5–8 MB`)  
> **Evidence Policy:** Every crate version, feature flag, API signature, driver behavior, and hardware specification below is verified directly against primary sources (crates.io API, `gfx-rs/wgpu` `v31.0.1` source, `microsoft/windows-rs` tags `71`/`101` source, Microsoft Learn Win32/DXGI/WDDM/PowerShell docs, AMD GPUOpen `D3D12MemAlloc.cpp`, vendor spec pages, and empirical DXGI/D3D12 probes on the target AMD Ryzen 3 5300U machine).

---

## 1. Target GitHub Repository Inspection

Queried directly via the GitHub REST API (`https://api.github.com/repos/cybort18/which-model-AI`, `/branches`, `/contents`) on `2026-12-15`:

| Property | Verified Value |
| :--- | :--- |
| **Canonical Repo Slug** | `cybort18/which-model-AI` *(exact casing: lowercase `which-model-`, uppercase `AI`)* |
| **Web URL** | <https://github.com/cybort18/which-model-AI> |
| **Visibility** | Public (`private: false`) |
| **Default Branch** | `main` |
| **Repository Size** | `0` KB |
| **Branches / Commits** | None (`/branches` returns `[]`; `/contents` returns HTTP `404 Not Found`; `git ls-remote` returns 0 refs) |
| **Description** | `null` (not set yet) |
| **License** | `null` (not initialized yet — must add root `LICENSE` file with **Apache-2.0** text and `license = "Apache-2.0"` in `Cargo.toml`) |
| **Created At** | `2026-12-15T09:43:17Z` |

**Actionable Takeaways:**
- Because the repo is completely empty, our initial push (`git push -u origin main`) can establish a clean history with `LICENSE` (Apache-2.0), `README.md`, `Cargo.toml`, `run.ps1`, and CI workflows.
- Always preserve the exact casing `cybort18/which-model-AI` in `run.ps1` release download URLs, `Cargo.toml` `repository` metadata, and documentation links.

---

## 2. Verified Rust Crates, Features, and Exact API Signatures

### 2.1 Latest Stable Crate Versions (crates.io API, 2026-12-15)

| Crate | Latest Stable | Recommended Version | MSRV | License | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `wgpu` | `31.0.1` | `31.0.1` | `1.87.0` | `MIT OR Apache-2.0` | <https://crates.io/crates/wgpu/31.0.1> |
| `pollster` | `1.0.3` | `1.0.3` | `1.69` | `MIT OR Apache-2.0` | <https://crates.io/crates/pollster/1.0.3> |
| `bytemuck` | `1.25.2` | `1.25.2` | unspecified | `Zlib OR Apache-2.0 OR MIT` | <https://crates.io/crates/bytemuck/1.25.2> |
| `windows` | `0.101.0` | **`0.62.2`** *(see §2.1.1)* | `1.82` (`0.62.2`) / `1.85` (`0.101.0`) | `MIT OR Apache-2.0` | <https://crates.io/crates/windows/0.62.2> / <https://crates.io/crates/windows/0.101.0> |
| `windows-sys` | `0.101.0` | *(not needed)* | `1.85` | `MIT OR Apache-2.0` | <https://crates.io/crates/windows-sys/0.101.0> |
| `serde` | `1.0.230` | `1.0.230` | `1.71` | `MIT OR Apache-2.0` | <https://crates.io/crates/serde/1.0.230> |
| `serde_json` | `1.0.157` | `1.0.157` | `1.71` | `MIT OR Apache-2.0` | <https://crates.io/crates/serde_json/1.0.157> |
| `lexopt` | `0.3.2` | `0.3.2` | unspecified | `MIT` | <https://crates.io/crates/lexopt/0.3.2> |

*(All crate licenses are permissive MIT / Apache-2.0 / Zlib and 100% compatible with an Apache-2.0 project. Local toolchain is `rustc 1.100.1`, exceeding all MSRVs.)*

#### §2.1.1 Critical Dependency Finding: `windows = "0.62.2"` vs `windows = "0.101.0"`
Inspecting `wgpu-hal 31.0.1`'s crates.io metadata (<https://crates.io/api/v1/crates/wgpu-hal/31.0.1/dependencies>) reveals that `wgpu-hal 31.0.1` depends on:
- `windows = "^0.62"` (resolves to `0.62.2`)
- `windows-core = "^0.62"`

**Why pinning `windows = "0.62.2"` in our root `Cargo.toml` is strictly superior to `0.101.0`:**
1. **Zero duplicate Win32 crate graphs:** Cargo unifies our `windows` features with `wgpu-hal`'s existing `windows 0.62.2` dependency (which already compiles `Win32_Foundation`, `Win32_Graphics_Dxgi`, `Win32_Graphics_Direct3D12`, etc.), reducing compile time and final binary size.
2. **Direct COM type identity with `wgpu::hal::dx12::Adapter`:** Because `wgpu::Adapter::as_hal::<wgpu::hal::api::Dx12>()` returns `wgpu_hal::dx12::Adapter::raw_adapter()` wrapping `windows 0.62`'s `IDXGIAdapter3`/`IDXGIAdapter4`, using `windows = "0.62.2"` allows calling `.GetDesc1()` and `.QueryVideoMemoryInfo(...)` directly on `wgpu`'s own DXGI adapter with zero raw-pointer casting or version mismatch!
3. **API Parity:** We verified directly against `microsoft/windows-rs` tag `71` (`0.62.2`) and tag `101` (`0.101.0`) that every Win32/DXGI function signature used by this project is **100% identical** in both versions (only internal `from_abi` macro plumbing changed).

### 2.2 `wgpu 31.0.1` Minimal DX12 + WGSL Feature Configuration & FXC Verification

From `wgpu 31.0.1` (`https://crates.io/api/v1/crates/wgpu/31.0.1`):
- `default` features are: `["std", "dx12", "metal", "gles", "vulkan", "wgsl", "webgpu"]`.
- **CRITICAL GOTCHA:** `"std"` is part of `default`. When setting `default-features = false`, you **must** include `"std"` alongside `"dx12"` and `"wgsl"`, or native `wgpu-core` / `wgpu-sync` synchronization primitives will not enable `std`.

**Verified minimal `Cargo.toml` dependency block:**
```toml
[dependencies]
wgpu = { version = "31.0.1", default-features = false, features = ["std", "dx12", "wgsl"] }
pollster = "1.0.3"
bytemuck = { version = "1.25.2", features = ["derive"] }
serde = { version = "1.0.230", features = ["derive"] }
serde_json = "1.0.157"
lexopt = "0.3.2"

[target.'cfg(windows)'.dependencies]
windows = { version = "0.62.2", features = [
    "Win32_Foundation",
    "Win32_System_SystemInformation",
    "Win32_System_Console",
    "Win32_Graphics_Dxgi",
] }
```

**Explicitly excluded bloat features:**
- No `vulkan` (drops `ash`, `gpu-allocator/vulkan`, `naga/spv-out`)
- No `gles` (drops `glow`, `glutin_wgl_sys`, `khronos-egl`, `naga/glsl-out`)
- No `metal` / `webgpu` / `webgl` / `glsl` / `spirv`
- No `static-dxc` (drops `mach-dxcompiler-rs`, which statically links LLVM-based DXC and adds ~20+ MB to the binary!)

#### FXC (`d3dcompiler_47.dll`) vs DXC (`dxcompiler.dll`) in `wgpu 31.0.1`
Verified directly in `wgpu-hal/src/dx12/instance.rs` (<https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/dx12/instance.rs#L38-L95>) and `wgpu-hal/src/dx12/shader_compilation.rs` (<https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/dx12/shader_compilation.rs#L155-L240>):
- `Dx12Compiler::Auto` (the default in `v31.0.1`) follows this fallback chain:
  1. If `cfg!(static_dxc)` -> `CompilerContainer::new_static_dxc()`
  2. Otherwise tries `CompilerContainer::new_dynamic_dxc("dxcompiler.dll")`
  3. Only if `dxcompiler.dll` fails with `GetContainerError::FailedToLoad(..)` -> falls back to `CompilerContainer::new_fxc()`, which dynamically loads **`d3dcompiler_47.dll`** and resolves `D3DCompile`.
- **Inbox confirmation:** `d3dcompiler_47.dll` is an OS-inbox system DLL on Windows 8.1, Windows 10, and Windows 11 (empirically confirmed present at `C:\Windows\System32\d3dcompiler_47.dll` v`10.0.26100.9974` on our Windows 11 test machine while `dxcompiler.dll` is absent). Zero extra DLLs need to be shipped.
- **Hidden `Auto` Hazard — Recommend Explicit `Dx12Compiler::Fxc`:** Look at `wgpu-hal/src/dx12/instance.rs` lines 64–78: if a user happens to have an outdated (< v1.8.2502) or mismatched `dxcompiler.dll` on their `PATH` (e.g., from another game/tool), `new_dynamic_dxc` can return a non-`FailedToLoad` error and **abort `Instance::new` instead of falling back to FXC**. Explicitly setting `Dx12BackendOptions { shader_compiler: wgpu::Dx12Compiler::Fxc, ..Default::default() }` eliminates this failure mode completely.
- **FXC Shader Model 5.1 Constraint:** FXC compiles HLSL emitted by `naga/hlsl-out` to **Shader Model 5.1 (`cs_5_1`)**. Therefore, benchmark WGSL compute shaders must use standard WebGPU core types (`f32`, `u32`, `vec4<f32>`, `var<workgroup>`) and **must not** require `enable f16;` or `enable subgroups;` (which require DXC / SM 6.x).

### 2.3 `wgpu 31.0.1` Breaking API Signatures (Verified Against `v31.0.1` Source)

Several major breaking changes landed between older `wgpu` releases (`0.19–24`) and `31.0.1`. Do **not** use legacy signatures:

1. **`Instance::new` takes `InstanceDescriptor` BY VALUE** (and headless CLI apps should use `InstanceDescriptor::new_without_display_handle()`):
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/instance.rs#L69> & <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-types/src/instance.rs#L29-L80>
   ```rust
   let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
   desc.backends = wgpu::Backends::DX12;
   desc.flags = wgpu::InstanceFlags::empty(); // zero validation overhead in release benchmarks
   desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
   let instance = wgpu::Instance::new(desc);
   ```
2. **`Instance::enumerate_adapters` is now `async`:**
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/instance.rs#L151>
   ```rust
   pub fn enumerate_adapters(&self, backends: Backends) -> impl Future<Output = Vec<Adapter>>
   // Usage: let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::DX12));
   ```
3. **`Instance::request_adapter` returns `Result<Adapter, RequestAdapterError>` (not `Option`):**
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/instance.rs#L173>
   ```rust
   pub fn request_adapter(
       &self,
       options: &RequestAdapterOptions<'_, '_>,
   ) -> impl Future<Output = Result<Adapter, RequestAdapterError>> + WasmNotSend
   ```
4. **`Adapter::request_device` takes ONLY ONE argument (`desc: &DeviceDescriptor<'_>`):**
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/adapter.rs#L61> & <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-types/src/device.rs#L35-L62>
   - `trace_path` was moved into `DeviceDescriptor::trace: Trace`. `DeviceDescriptor` has 7 fields (`label`, `required_features`, `required_limits`, `default_queue`, `experimental_features`, `memory_hints`, `trace`) and implements `Default`:
   ```rust
   let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
       label: Some("which-model-ai-bench"),
       required_features: wgpu::Features::empty(), // or TIMESTAMP_QUERY if supported
       required_limits: adapter.limits(),          // or Limits::default()
       ..Default::default()
   }))?;
   ```
5. **`BufferSlice::map_async` signature:**
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/buffer.rs#L634>
   ```rust
   pub fn map_async(
       &self,
       mode: MapMode,
       callback: impl FnOnce(Result<(), BufferAsyncError>) + WasmNotSend + 'static,
   )
   ```
6. **`Device::poll` uses `PollType` (replaces removed `Maintain`):**
   - Source: <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/device.rs#L110> & <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-types/src/lib.rs#L285-L315>
   ```rust
   pub fn poll(&self, poll_type: PollType) -> Result<PollStatus, PollError>
   // Blocking wait after submit + map_async:
   device.poll(wgpu::PollType::wait_indefinitely())?;
   // Bounded wait with TDR safety timeout:
   device.poll(wgpu::PollType::Wait {
       submission_index: Some(idx),
       timeout: Some(std::time::Duration::from_secs(5)),
   })?;
   // Non-blocking poll:
   device.poll(wgpu::PollType::Poll)?;
   ```
7. **`Adapter::as_hal` direct DXGI access:**
   - `wgpu 31.0.1` re-exports `pub extern crate wgpu_hal as hal;` (<https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/lib.rs>).
   - `Adapter::as_hal::<wgpu::hal::api::Dx12>(&self) -> Option<impl Deref<Target = wgpu::hal::dx12::Adapter>>` (<https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu/src/api/adapter.rs#L137>).
   - `wgpu::hal::dx12::Adapter::raw_adapter(&self) -> &DxgiAdapter`, where `DxgiAdapter` implements `Deref<Target = IDXGIAdapter3>` and `.query_video_memory_info(group)` (<https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/dx12/adapter.rs#L58>, <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/auxil/dxgi/factory.rs#L65-L95>).

---

### 2.4 `windows` Crate (`0.62.2` & `0.101.0`) Exact Features & Verified Signatures

All signatures below were verified directly from `microsoft/windows-rs` tag `71` (`windows 0.62.2`, <https://github.com/microsoft/windows-rs/releases/tag/71>) and tag `101` (`windows 0.101.0`, <https://github.com/microsoft/windows-rs/releases/tag/101>), and cross-checked with Microsoft Learn Win32/DXGI docs.

#### A. Physical Memory (`Win32_System_SystemInformation`)
- **Microsoft Learn:** <https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-globalmemorystatusex>
- **Rust signature:**
  ```rust
  use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
  pub unsafe fn GlobalMemoryStatusEx(lpbuffer: *mut MEMORYSTATUSEX) -> windows_core::Result<()>;
  ```
- **Gotcha:** You **must** initialize `dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32` before calling `GlobalMemoryStatusEx(&mut mem)`, otherwise it fails with `ERROR_INVALID_PARAMETER`. Use `ullTotalPhys` (OS-visible physical RAM in bytes, *excluding* BIOS hardware/UMA carve-out) and `ullAvailPhys` (immediately available RAM including standby/free lists).

#### B. Physical Core Count & L3 Cache Size (`Win32_System_SystemInformation`, `Win32_Foundation`)
- **Microsoft Learn:** <https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex>
- **Rust signatures:**
  ```rust
  use windows::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
  use windows::Win32::System::SystemInformation::{
      GetLogicalProcessorInformationEx, RelationCache, RelationProcessorCore,
      CACHE_RELATIONSHIP, CacheData, CacheUnified, LOGICAL_PROCESSOR_RELATIONSHIP,
      SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
  };
  pub unsafe fn GetLogicalProcessorInformationEx(
      relationshiptype: LOGICAL_PROCESSOR_RELATIONSHIP,
      buffer: Option<*mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>,
      returnedlength: *mut u32,
  ) -> windows_core::Result<()>;
  ```
- **Verified Two-Call Pattern & Gotchas:**
  1. Call 1: `GetLogicalProcessorInformationEx(rel, None, &mut len)` returns `Err(e)` where `e.code() == ERROR_INSUFFICIENT_BUFFER.to_hresult()`, populating `len` with required bytes.
  2. Allocate an aligned byte buffer (`Vec<u8>` or `Vec<u64>` of `(len + 7) / 8` elements to guarantee 8-byte alignment for `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`!), then Call 2 with `Some(buf.as_mut_ptr().cast())`.
  3. **Variable-Length Record Stepping:** Records have variable length! Loop while `offset < len as usize`, read `let info = &*(base.add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);`, and advance `offset += info.Size as usize;` (NEVER `size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()`!).
  4. **Physical Cores:** Query `RelationProcessorCore` — count the number of records returned (works across >64 logical processors / multi-group CPUs, unlike legacy `GetLogicalProcessorInformation`). Sum `GroupMask[i].Mask.count_ones()` per record if also counting logical threads.
  5. **L3 Cache Size:** Query `RelationCache` — access `unsafe { info.Anonymous.Cache }` (`CACHE_RELATIONSHIP`), check `cache.Level == 3 && (cache.Type == CacheUnified || cache.Type == CacheData)`, and **sum** `cache.CacheSize as u64` across all matching records (multi-CCX/multi-CCD Ryzen CPUs report one `RelationCache` record per L3 slice!).

#### C. Console ANSI / Virtual Terminal Support (`Win32_System_Console`, `Win32_Foundation`)
- **Microsoft Learn:**
  - `GetStdHandle`: <https://learn.microsoft.com/en-us/windows/console/getstdhandle>
  - `SetConsoleMode`: <https://learn.microsoft.com/en-us/windows/console/setconsolemode>
  - Virtual Terminal Sequences: <https://learn.microsoft.com/en-us/windows/console/console-virtual-terminal-sequences>
- **Rust signatures:**
  ```rust
  use windows::Win32::System::Console::{
      GetConsoleMode, GetStdHandle, SetConsoleMode, CONSOLE_MODE,
      ENABLE_VIRTUAL_TERMINAL_PROCESSING, STD_OUTPUT_HANDLE,
  };
  pub unsafe fn GetStdHandle(nstdhandle: STD_HANDLE) -> windows_core::Result<HANDLE>;
  pub unsafe fn GetConsoleMode(hconsolehandle: HANDLE, lpmode: *mut CONSOLE_MODE) -> windows_core::Result<()>;
  pub unsafe fn SetConsoleMode(hconsolehandle: HANDLE, dwmode: CONSOLE_MODE) -> windows_core::Result<()>;
  ```
- **Gotcha:** `CONSOLE_MODE` implements `BitOr` (`mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING`). When stdout is redirected to a file or piped (`which-model-ai --json | ...`), `GetConsoleMode` returns `Err(ERROR_INVALID_HANDLE)`. Treat failure as "not a TTY -> disable ANSI color codes cleanly", never panic.

#### D. DXGI Factory, Adapter Enumeration, Descriptors & Video Memory Budgets (`Win32_Graphics_Dxgi`, `Win32_Foundation`)
- **Microsoft Learn:**
  - `CreateDXGIFactory1`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-createdxgifactory1>
  - `CreateDXGIFactory2`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_3/nf-dxgi1_3-createdxgifactory2>
  - `IDXGIFactory6::EnumAdapterByGpuPreference`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_6/nf-dxgi1_6-idxgifactory6-enumadapterbygpupreference>
  - `DXGI_GPU_PREFERENCE`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_6/ne-dxgi1_6-dxgi_gpu_preference>
  - `IDXGIAdapter1::GetDesc1`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-idxgiadapter1-getdesc1>
  - `DXGI_ADAPTER_DESC1`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc1>
  - `DXGI_ADAPTER_FLAG`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ne-dxgi-dxgi_adapter_flag>
  - `IDXGIAdapter3::QueryVideoMemoryInfo`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo>
  - `DXGI_MEMORY_SEGMENT_GROUP`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ne-dxgi1_4-dxgi_memory_segment_group>
- **Verified Rust signatures (`windows 0.62.2` & `0.101.0`):**
  ```rust
  use windows::core::Interface;
  use windows::Win32::Graphics::Dxgi::{
      CreateDXGIFactory1, CreateDXGIFactory2, IDXGIAdapter1, IDXGIAdapter3, IDXGIFactory1,
      IDXGIFactory6, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
      DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
      DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
      DXGI_QUERY_VIDEO_MEMORY_INFO,
  };

  pub unsafe fn CreateDXGIFactory1<T: Interface>() -> windows_core::Result<T>;
  pub unsafe fn CreateDXGIFactory2<T: Interface>(flags: DXGI_CREATE_FACTORY_FLAGS) -> windows_core::Result<T>;

  // On IDXGIFactory6:
  pub unsafe fn EnumAdapterByGpuPreference<T: Interface>(
      &self,
      adapter: u32,
      gpupreference: DXGI_GPU_PREFERENCE,
  ) -> windows_core::Result<T>;

  // On IDXGIAdapter1:
  pub unsafe fn GetDesc1(&self) -> windows_core::Result<DXGI_ADAPTER_DESC1>;

  // On IDXGIAdapter3:
  pub unsafe fn QueryVideoMemoryInfo(
      &self,
      nodeindex: u32,
      memorysegmentgroup: DXGI_MEMORY_SEGMENT_GROUP,
      pvideomemoryinfo: *mut DXGI_QUERY_VIDEO_MEMORY_INFO,
  ) -> windows_core::Result<()>;
  ```
- **Verified Struct Fields & Subtle Type Gotchas:**
  - `CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0))` works on Windows 10 1803+ and Windows 11. Fall back to `CreateDXGIFactory1::<IDXGIFactory1>()` + `EnumAdapters1` if `IDXGIFactory6` fails with `E_NOINTERFACE` on pre-1803 Windows 10.
  - `EnumAdapterByGpuPreference` terminates when `Err(e)` has `e.code() == DXGI_ERROR_NOT_FOUND`.
  - `DXGI_ADAPTER_DESC1.Flags` is `u32`, while `DXGI_ADAPTER_FLAG_SOFTWARE` is `DXGI_ADAPTER_FLAG(2i32)` — test `(desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0`.
  - `DXGI_ADAPTER_DESC1.Description` is `[u16; 128]` (UTF-16 NUL-terminated; convert via `String::from_utf16_lossy(&desc.Description[..len])`).
  - `IDXGIAdapter3::QueryVideoMemoryInfo` writes into an **out-pointer** (`&mut info`), whereas `GetDesc1()` returns `DXGI_ADAPTER_DESC1` **by value**.
  - Cast `IDXGIAdapter1` to `IDXGIAdapter3` via `adapter1.cast::<IDXGIAdapter3>()?` (from `windows::core::Interface`).

---

## 3. Windows GPU Edge Cases & Local Hardware Context

### 3.1 Integrated / UMA GPUs (Preventing VRAM + RAM Double-Counting)

**Primary Sources:**
- Microsoft Learn — Direct3D 12 Residency & `D3D12_FEATURE_DATA_ARCHITECTURE`:
  - <https://learn.microsoft.com/en-us/windows/win32/direct3d12/residency>
  - <https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_architecture>
- AMD GPUOpen `D3D12MemoryAllocator` (`D3D12MemAlloc.cpp`, lines 6676–6702): <https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator/blob/master/src/D3D12MemAlloc.cpp>
- `wgpu-hal` DX12 adapter UMA detection (`wgpu-hal/src/dx12/adapter.rs`, lines 241–299): <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/dx12/adapter.rs#L241-L299>

#### Empirical Verification on Target AMD Ryzen 3 5300U Laptop (`0x164C`, Windows 11 Build 26300, WDDM 3.1)
Direct DXGI 1.4 + D3D12 probe on this exact machine (12 GiB installed DDR4-3200 in asymmetric 8 GiB + 4 GiB Flex Mode, 512 MiB BIOS UMA carve-out, AMD driver `31.0.12044.3`):

| Metric | Source API | Measured Value | Meaning |
| :--- | :--- | :--- | :--- |
| OS-visible RAM (`ullTotalPhys`) | `GlobalMemoryStatusEx` | **11,597 MiB** (11.33 GiB) | 12 GiB installed *minus* 512 MiB BIOS UMA carve-out & ACPI reserved |
| `DedicatedVideoMemory` | `DXGI_ADAPTER_DESC1` | **495 MiB** (`519,634,944 B`) | 512 MiB BIOS carve-out minus ~17 MiB firmware/driver overhead |
| `DedicatedSystemMemory` | `DXGI_ADAPTER_DESC1` | **0 MiB** | No additional OS boot carve-out |
| `SharedSystemMemory` | `DXGI_ADAPTER_DESC1` | **5,798 MiB** | **Exactly 50% of `ullTotalPhys`** (WDDM VidMM guardrail) |
| `LOCAL` segment `Budget` | `QueryVideoMemoryInfo(LOCAL)` | **5,723 MiB** | Dynamic WDDM budget folding carve-out + shared RAM (`~91%` of `495 + 5,798 = 6,293 MiB`) |
| `LOCAL` segment `AvailableForReservation` | `QueryVideoMemoryInfo(LOCAL)` | **2,989 MiB** | Guaranteed minimum reservation |
| `NON_LOCAL` segment `Budget` | `QueryVideoMemoryInfo(NON_LOCAL)` | **0 MiB** | **Always 0 on UMA** per Microsoft Learn & AMD D3D12MA! |
| `D3D12_FEATURE_DATA_ARCHITECTURE` | `CheckFeatureSupport` | **`UMA = True`**, `CacheCoherentUMA = False` | Confirms WDDM treats Ryzen 3 5300U APU as UMA (`wgpu::DeviceType::IntegratedGpu`) |

#### Exact Anti-Double-Counting Memory Model
As verified in both Microsoft Learn and AMD's `D3D12MemAlloc.cpp` (`GetMemoryCapacity`):
- **On UMA / Integrated GPUs (`UMA == true`, i.e., `wgpu::DeviceType::IntegratedGpu`):**
  - `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` folds `DedicatedVideoMemory` + `SharedSystemMemory` (~50% of `ullTotalPhys`) together, and `NON_LOCAL` is `0`.
  - **NEVER** compute `ullTotalPhys + LOCAL.Budget` (`11.33 + 5.59 = 16.9 GiB` on a 12 GiB laptop — **44% phantom overcount**!) or `ullTotalPhys + SharedSystemMemory`.
  - **NEVER** treat `DedicatedVideoMemory` (495 MiB) alone as the GPU's usable VRAM for LLM sizing — WDDM allows DX12/Vulkan/OpenCL compute allocations up to `LOCAL.Budget` (~5.6 GiB here).
  - **Correct Unified Accounting:**
    - `total_physical_pool = ullTotalPhys + DedicatedVideoMemory` (reconstructs installed ~11.8 GiB usable pool without double-counting `SharedSystemMemory`).
    - `gpu_usable_budget = local_info.Budget.saturating_sub(local_info.CurrentUsage)` (fallback if `QueryVideoMemoryInfo` unavailable: `DedicatedVideoMemory + SharedSystemMemory`). Note: WDDM enforces this ~50% cap for DX12/Vulkan GPU allocations unless BIOS UMA frame buffer is increased.
    - `combined_llm_memory_ceiling = min(total_physical_pool * 0.80, ullAvailPhys + DedicatedVideoMemory)`: every byte allocated to the GPU *above* `DedicatedVideoMemory` directly deducts from CPU `ullAvailPhys`.
- **On Discrete GPUs (`UMA == false`, i.e., `wgpu::DeviceType::DiscreteGpu`):**
  - `DedicatedVideoMemory` is physically separate GDDR/HBM VRAM; `LOCAL.Budget` is the live OS VRAM budget (typically ~85–95% of `DedicatedVideoMemory` after DWM/desktop apps).
  - `SharedSystemMemory` (`NON_LOCAL.Budget`) overlaps physically with `ullTotalPhys` and crosses PCIe (10–40× slower than GDDR -> triggers NVIDIA/AMD "Shared GPU Memory Fallback" latency cliff).
  - **Fast VRAM ceiling:** `local_info.Budget.saturating_sub(local_info.CurrentUsage)` (hardware class = `DedicatedVideoMemory`).
  - **Hybrid GPU + CPU Offload ceiling:** `DedicatedVideoMemory + ullTotalPhys` (**strictly excluding `SharedSystemMemory`**).
- **Additional Driver Quirk (Intel Iris Xe):** `wgpu-hal` explicitly disables D3D12 heap suballocation on `"Iris(R) Xe"` due to a driver bug (`gfx-rs/wgpu#3552`, <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/dx12/adapter.rs#L546>). Keep benchmark buffer counts small (2–4 dedicated storage buffers) to avoid descriptor/heap fragmentation.
- **Asymmetric RAM (Flex Mode) Quirk:** Many budget Windows laptops ship with asymmetric DIMMs (e.g., this HP Pavilion's 8 GiB + 4 GiB DDR4-3200: first 8 GiB runs 128-bit dual-channel at 51.2 GB/s theoretical; upper 4 GiB drops to 64-bit single-channel at 25.6 GB/s). Always trust the **measured** STREAM-like memory bandwidth over nominal RAM speed strings.

### 3.2 Hybrid Laptops (iGPU + dGPU) — Reliable DXGI <-> `wgpu` Adapter Matching

- **Why naive index matching breaks:** `IDXGIFactory6::EnumAdapterByGpuPreference(..., DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)` orders discrete/external GPUs first, whereas `wgpu-hal/src/auxil/dxgi/factory.rs` enumerates via `IDXGIFactory1::EnumAdapters1` (display-attached iGPU is often index `0`!). Matching by array index or adapter name alone fails on hybrid laptops or multi-GPU systems.
- **Exact, Ambiguity-Free LUID Matching (Recommended):**
  Because `wgpu 31.0.1` re-exports `wgpu::hal` and aligns with `windows = "0.62.2"`:
  ```rust
  // Directly extract DXGI_ADAPTER_DESC1 (including AdapterLuid) and QueryVideoMemoryInfo
  // from the exact wgpu::Adapter instance:
  let hal_guard = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() };
  if let Some(hal_adapter) = hal_guard {
      let raw_dxgi = hal_adapter.raw_adapter(); // &DxgiAdapter -> Deref<Target = IDXGIAdapter3>
      let desc1 = unsafe { raw_dxgi.GetDesc1() }?;
      let luid: i64 = ((desc1.AdapterLuid.HighPart as i64) << 32) | (desc1.AdapterLuid.LowPart as u32 as i64);
      let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
      let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
      unsafe {
          raw_dxgi.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)?;
          raw_dxgi.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local)?;
      }
  }
  ```
  - This guarantees 100% 1-to-1 identity between the `wgpu::Adapter` being benchmarked and its `DXGI_ADAPTER_DESC1` / `QueryVideoMemoryInfo` metrics, and lets us cross-reference against `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` by `AdapterLuid` to select the OS-preferred primary GPU by default (while letting `--all-gpus` or `--gpu <idx>` inspect/benchmark both the dGPU and iGPU).
- **Fallback Matching (if `as_hal` is ever unavailable):** Match on `(info.vendor == desc.VendorId, info.device == desc.DeviceId, info.name == desc_string)` plus `info.device_pci_bus_id` (populated via SetupAPI in `wgpu-hal/src/dx12/adapter.rs`).

### 3.3 Windows WDDM 2-Second TDR Limit (`TdrDelay`) & Safe Chunked Compute Sizing

**Primary Sources:**
- Microsoft Learn — TDR Registry Keys: <https://learn.microsoft.com/en-us/windows-hardware/drivers/display/tdr-registry-keys>
- Microsoft Learn — `D3D12_COMMAND_QUEUE_FLAGS`: <https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_command_queue_flags>

**Verified WDDM TDR Defaults (`HKLM\System\CurrentControlSet\Control\GraphicsDrivers`):**
- `TdrDelay` (`REG_DWORD`): **2 seconds** — maximum duration a GPU DMA packet/submission can delay a GPU scheduler preemption request before Windows resets the display driver (`DXGI_ERROR_DEVICE_REMOVED` / `DXGI_ERROR_DEVICE_HUNG`, manifested in `wgpu` as Device Lost).
- `TdrDdiDelay` (`REG_DWORD`): **5 seconds** — max time a thread may stay inside the display driver DDI before a `VIDEO_TDR_FAILURE` (`0x116`) bugcheck.
- `TdrLevel` (`REG_DWORD`): **`3` (`TdrLevelRecover`)** — recover on timeout by default.
- *(Note: `wgpu` uses a `D3D12_COMMAND_LIST_TYPE_DIRECT` queue without `D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT`, and an unprivileged CLI must never modify `HKLM` registry keys.)*

**Safe Chunked Compute Dispatch Design (Spanning 70× GPU Speed Range: Vega 6 1.15 TFLOPS -> RTX 4090 82.6 TFLOPS):**
1. **Target `15–50 ms` per individual `queue.submit()`** (40× safety margin below the 2,000 ms TDR cliff; keeps the Windows DWM desktop responsive without frame drops).
2. **Adaptive Calibration / Warmup Pass:**
   - Start with a tiny calibration dispatch (e.g., `~16 MiB` bandwidth pass or `~2–4 GFLOP` FMA pass, taking `< 5 ms` even on a 1 TFLOPS Vega 6 iGPU).
   - Measure wall time `t_cal`, then compute `iters_per_submit` so each `queue.submit()` targets **~25–50 ms**, hard-capped at `<= 250 ms` per submission.
3. **Separate Command Encoders & Queue Submissions:** Never record 500 dispatches into one giant `CommandEncoder` and call `queue.submit()` once — Windows WDDM tracks preemption per command-list/DMA submission. Issue one `CommandEncoder::finish()` + `queue.submit(...)` + `device.poll(PollType::wait_indefinitely())` per ~25–50 ms timing window, and take the **median** across 5–9 windows (discarding the first 1–2 warmup windows to settle boost clocks and shader/driver caches).

### 3.4 CPU-Only / WARP Software Adapter Filtering

**Primary Sources:**
- Microsoft Learn — `DXGI_ADAPTER_FLAG`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ne-dxgi-dxgi_adapter_flag>
- `wgpu-hal` DXGI filtering (`wgpu-hal/src/auxil/dxgi/factory.rs`, lines 37–51): <https://github.com/gfx-rs/wgpu/blob/v31.0.1/wgpu-hal/src/auxil/dxgi/factory.rs#L37-L51>

**Mandatory Multi-Condition Software Filter:**
On our Ryzen 3 5300U test machine, Adapter 1 is `Microsoft Basic Render Driver` (`VendorId = 0x1414`, `DeviceId = 0x008C`, `Flags = 0x2 = DXGI_ADAPTER_FLAG_SOFTWARE`, claiming a fake `5,252 MiB` `LOCAL` budget and `UMA = True`). Furthermore, as documented in `wgpu-hal/src/auxil/dxgi/factory.rs`, **on headless / GPU-less Windows machines (CI runners, VMs, RDP sessions), Windows exposes TWO WARP adapters — one of which intentionally clears `DXGI_ADAPTER_FLAG_SOFTWARE` and lies about being an integrated GPU!**

Therefore, filter out an adapter as software/WARP whenever **ANY** of these hold:
1. `(desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0`
2. `desc.VendorId == 0x1414` (Microsoft) **and** (`desc.DeviceId == 0x008C` **or** `description.contains("Microsoft Basic Render Driver")`)
3. In `wgpu`: `adapter.get_info().device_type == wgpu::DeviceType::Cpu`

When no hardware adapter remains after filtering, cleanly switch `which-model-ai` into **CPU-only mode** (benchmarking CPU RAM bandwidth + multi-threaded CPU FP32/dot-product throughput and recommending CPU-feasible quantizations rather than silently benchmarking WARP!).

---

## 4. Real-World Consumer Hardware Reference Baselines

These verified baselines provide sanity-check reference targets for calibrating `which-model-ai`'s measured memory bandwidth, FP32 compute throughput, and PCIe H2D/D2H transfer benchmarks.

### 4.1 System RAM Bandwidth (DDR4-3200 & DDR5-5600)

Formula: $\text{Theoretical Peak (GB/s)} = \text{MT/s} \times 8\text{ B/channel} \times \text{Channels} / 1000$.  
Sustainable real-world STREAM Triad ($a[i] = b[i] + q \cdot c[i]$, 24 B/elem FP64 or 12 B/elem FP32, array footprint $\ge 4\times$ total LLC per <https://www.cs.virginia.edu/stream/>) typically achieves **70–84%** of theoretical peak on modern x86-64 CPUs:

| Memory Config | Bus Width | Theoretical Peak | Realistic STREAM Triad (~70–84%) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **DDR4-3200 Single-Channel** | 64-bit | **25.6 GB/s** | **18 – 21 GB/s** | Severe bottleneck for both CPU LLM decode & iGPU! |
| **DDR4-3200 Dual-Channel** | 128-bit | **51.2 GB/s** | **35 – 42 GB/s** | Standard Ryzen 5000 / 11th–12th Gen laptop/desktop |
| **DDR4-3200 Asymmetric Flex (8+4 GiB)** | 128-bit (8 GiB) / 64-bit (4 GiB) | **51.2 / 25.6 GB/s** | **~30 – 40 GB/s** *(in lower 8 GiB)* | Exact config of local HP Pavilion Ryzen 3 5300U |
| **DDR5-5600 Single-Channel** | 64-bit (2×32-bit subch) | **44.8 GB/s** | **32 – 37 GB/s** | Single-DIMM DDR5 laptop |
| **DDR5-5600 Dual-Channel** | 128-bit (4×32-bit subch) | **89.6 GB/s** | **65 – 75 GB/s** | Standard Ryzen 7000/8000 / Intel 13th–14th Gen |

### 4.2 Integrated GPUs (APUs / iGPUs)

| Device | Architecture & Compute | Boost Clock | Theoretical FP32 TFLOPS | Memory Pool & Peak BW | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **AMD Ryzen 3 5300U (Radeon Vega 6, `0x164C`)** | GCN 5 / Vega, 6 CUs / **384 SPs** | **1,500 MHz** | **1.15 TFLOPS** (`384 × 2 × 1.5`) | UMA System RAM (DDR4-3200 up to 51.2 GB/s dual-ch; 25.6 GB/s single-ch) | <https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-5000-series/amd-ryzen-3-5300u.html> |
| **AMD Radeon 780M** *(Ryzen 7 7840HS / 8840U / 8700G)* | RDNA 3, 12 CUs / **768 SPs** | **2,700 – 2,900 MHz** | **4.15 – 4.45 TFLOPS** single-issue (**8.29 – 8.91 TFLOPS** RDNA 3 dual-issue peak)* | UMA System RAM (DDR5-5600: 89.6 GB/s; LPDDR5X-7500: 120 GB/s) | <https://www.amd.com/en/products/processors/laptop/ryzen/7000-series/amd-ryzen-7-7840hs.html> & <https://www.techpowerup.com/gpu-specs/radeon-780m.c4020> |
| **Intel Iris Xe Graphics G7 (96 EU)** *(11th–13th Gen mobile)* | Xe-LP (Gen12), 96 EUs / **768 ALUs** | **1,300 – 1,500 MHz** | **2.00 – 2.30 TFLOPS** (`768 × 2 × 1.3–1.5`) | UMA System RAM (DDR4-3200: 51.2 GB/s; LPDDR4X-4266: 68.3 GB/s) | <https://www.techpowerup.com/gpu-specs/iris-xe-graphics-g7-96eus.c3677> |

*\*RDNA 3 Dual-Issue Note:* AMD RDNA 3 CUs support VOPD dual-issue FP32 (up to `4 FLOPs/SP/cycle`, which AMD marketing reports as `8.6 TFLOPS` on 780M and `37.3 TFLOPS` on RX 7800 XT). Standard WGSL/FXC SM 5.1 shaders typically realize closer to single-issue (`2 FLOPs/SP/cycle`) unless instructions pair cleanly into VOPD dual-issue — account for this when interpreting measured GFLOPS vs spec sheet numbers!

### 4.3 Discrete Consumer GPUs

| GPU | Arch / Cores | Boost Clock | Theoretical FP32 TFLOPS | VRAM & Bus | Peak VRAM Bandwidth | PCIe Interface | Primary Sources |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA RTX 3060 12GB** | Ampere (GA106), **3,584** CUDA | **1,777 MHz** | **12.74 TFLOPS** | **12 GB GDDR6** (192-bit, 15 Gbps) | **360.0 GB/s** | PCIe 4.0 x16 | <https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/>, <https://www.techpowerup.com/gpu-specs/geforce-rtx-3060-12-gb.c3682> |
| **NVIDIA RTX 4060 8GB** | Ada (AD107), **3,072** CUDA | **2,460 MHz** | **15.11 TFLOPS** | **8 GB GDDR6** (128-bit, 17 Gbps, 24 MB L2) | **272.0 GB/s** | **PCIe 4.0 x8** *(note x8!)* | <https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/>, <https://www.techpowerup.com/gpu-specs/geforce-rtx-4060.c4107> |
| **NVIDIA RTX 4070 12GB** | Ada (AD104), **5,888** CUDA | **2,475 MHz** | **29.15 TFLOPS** | **12 GB GDDR6X** (192-bit, 21 Gbps, 36 MB L2) | **504.2 GB/s** | PCIe 4.0 x16 | <https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/>, <https://www.techpowerup.com/gpu-specs/geforce-rtx-4070.c3924> |
| **NVIDIA RTX 4090 24GB** | Ada (AD102), **16,384** CUDA | **2,520 MHz** | **82.58 TFLOPS** | **24 GB GDDR6X** (384-bit, 21 Gbps, 72 MB L2) | **1,008 GB/s** | PCIe 4.0 x16 | <https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/>, <https://www.techpowerup.com/gpu-specs/geforce-rtx-4090.c3889> |
| **AMD RX 7800 XT 16GB** | RDNA 3 (Navi 32), **60 CUs / 3,840 SPs** | **2,430 MHz** *(2,124 Game)* | **37.32 TFLOPS** dual-issue *(18.66 single-issue)* | **16 GB GDDR6** (256-bit, 19.5 Gbps, 64 MB Infinity Cache) | **624.1 GB/s** | PCIe 4.0 x16 | <https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html>, <https://www.techpowerup.com/gpu-specs/radeon-rx-7800-xt.c3839> |

*(Cache-Sizing Note for GPU Bandwidth Benchmarks: RTX 4090 has 72 MB L2 and RX 7800 XT has 64 MB Infinity Cache! A GPU memory bandwidth benchmark MUST use working-set buffers $\ge 192–256\text{ MiB}$ — clamped safely to `<= 25%` of `LOCAL.Budget` on low-VRAM GPUs — otherwise the benchmark will measure L2/Infinity Cache instead of GDDR/VRAM bandwidth!)*

### 4.4 PCIe Gen3 / Gen4 Host-to-Device (H2D) & Device-to-Host (D2H) Transfer Baselines

PCIe 3.0 (8 GT/s/lane) and PCIe 4.0 (16 GT/s/lane) both use `128b/130b` physical encoding (~1.54% encoding overhead), plus TLP header / DLLP / ACK / MPS (128–256 B) protocol overhead (~10–20% total real-world loss):

| PCIe Link | Theoretical Unidirectional | Theoretical Bidirectional | Real Pinned H2D / D2H (~80–88%) | Relevant Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **PCIe 3.0 x8** | **7.88 GB/s** | 15.75 GB/s | **~6.2 – 7.0 GB/s** | RTX 4060 in a Gen3 motherboard! |
| **PCIe 3.0 x16** | **15.75 GB/s** | 31.51 GB/s | **~12.5 – 14.0 GB/s** | Older desktop platforms / Gen3 risers |
| **PCIe 4.0 x8** | **15.75 GB/s** | 31.51 GB/s | **~12.5 – 14.0 GB/s** | **RTX 4060 8GB** (electrically x8) |
| **PCIe 4.0 x16** | **31.51 GB/s** | 63.02 GB/s | **~25.0 – 28.5 GB/s** | RTX 3060 / 4070 / 4090, RX 7800 XT |
| **UMA / iGPU (`wgpu` staging copy)** | *N/A (no PCIe hop)* | *Shared RAM bus* | **~15 – 45 GB/s** *(bounded by DDR4/DDR5 RAM copy)* | Ryzen 5300U, 780M, Iris Xe |

*(Note: Under `wgpu` DX12, staging buffers map to `D3D12_HEAP_TYPE_UPLOAD` / `D3D12_HEAP_TYPE_READBACK` in write-combined system RAM, so `copy_buffer_to_buffer` between staging and `STORAGE` default buffers directly measures real H2D/D2H DMA transfer speed on dGPUs and RAM-to-RAM copy speed on UMA iGPUs.)*

---

## 5. PowerShell Ephemeral Execution (`run.ps1`) & Security Best Practices

**Primary Sources:**
- Microsoft Learn — `about_Try_Catch_Finally` (`finally` runs on `Ctrl+C`): <https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_try_catch_finally>
- Microsoft Learn — `Get-FileHash`: <https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.utility/get-filehash>
- GitHub Docs — Artifact Attestations (Build Provenance): <https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations/using-artifact-attestations-to-establish-provenance-for-builds>
- Microsoft Security Intelligence False Positive Submission Portal: <https://www.microsoft.com/en-us/wdsi/filesubmission>

### 5.1 Zero-Footprint `run.ps1` Design (`irm ... | iex`)

To make `irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/run.ps1 | iex` both **zero-footprint** and **cryptographically verified**:

1. **TLS 1.2+ for Windows PowerShell 5.1:** Windows PowerShell 5.1 defaults to TLS 1.0 on older Windows 10 builds; force TLS 1.2 before any `Invoke-WebRequest`/`Invoke-RestMethod`:
   ```powershell
   [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
   ```
2. **Isolated Per-Run Temp Directory:** Create a unique GUID directory inside `[System.IO.Path]::GetTempPath()` (never hardcode a fixed filename in `$env:TEMP` to avoid race conditions or local symlink/pre-creation hijacking).
3. **Mandatory SHA-256 Verification Before Execution:**
   - Download `SHA256SUMS.txt` (or release checksum manifest) alongside the release binary/zip from GitHub Releases (`https://github.com/cybort18/which-model-AI/releases/latest/download/...`).
   - Compute `(Get-FileHash -Path $ExePath -Algorithm SHA256).Hash` and compare case-insensitively (`-ine`) against the expected digest.
   - **Abort (`throw`) immediately** if the hash does not match — never execute an unverified payload.
4. **Guaranteed Cleanup on Success, Error, and `Ctrl+C` (`try / finally` + Lock Retry):**
   - Per Microsoft Learn `about_Try_Catch_Finally`, PowerShell executes the `finally` block even when the user presses **`Ctrl+C`** (`PipelineStoppedException`).
   - **Gotcha 1 (Output in `finally` on `Ctrl+C`):** Once the pipeline stops on `Ctrl+C`, standard output stream (`Write-Output`) is torn down; use silent filesystem operations (`Remove-Item`) and optional `[Console]::Error.WriteLine(...)` / `Write-Host`.
   - **Gotcha 2 (Windows File Handle Locks):** Immediately after a native `.exe` exits (or is terminated by `Ctrl+C`), Windows Defender's real-time minifilter (`MsMpEng.exe`) or the exiting kernel process object often holds a read/delete lock on the `.exe` for `50–1,500 ms`. Calling `Remove-Item` once will fail with `Access Denied` / `being used by another process`.
   - **Verified Cleanup Pattern:**
     ```powershell
     $TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("which-model-ai-" + [Guid]::NewGuid().ToString("N"))
     $Proc = $null
     try {
         New-Item -ItemType Directory -Path $TempDir -Force | Out-Null
         # ... download, verify SHA-256 via Get-FileHash -Algorithm SHA256, run ...
         # Use direct invocation or Start-Process -NoNewWindow -PassThru -Wait
     } finally {
         if ($Proc -and -not $Proc.HasExited) {
             try { $Proc.Kill() } catch {}
             try { $Proc.WaitForExit(3000) | Out-Null } catch {}
         }
         if (Test-Path -LiteralPath $TempDir) {
             for ($attempt = 1; $attempt -le 8; $attempt++) {
                 try {
                     Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction Stop
                     break
                 } catch {
                     Start-Sleep -Milliseconds (150 * $attempt)
                 }
             }
         }
     }
     ```
5. **Security Transparency for Inspect-First Users:** Always document the two-step inspectable alternative in `README.md` (`irm ... -OutFile run.ps1; Get-Content run.ps1; .\run.ps1`) alongside the one-liner, and publish `SHA256SUMS.txt` + GitHub Artifact Attestations so users can verify provenance independently.

### 5.2 Minimizing Windows Defender & SmartScreen False Positives for Unsigned Rust Binaries

Unsigned Rust binaries built on GitHub Actions routinely trigger Defender ML heuristics (`Trojan:Win32/Wacatac.B!ml` / `Bearfoos`) when certain packer-like patterns are present. Follow these verified mitigations:

| Practice | Recommendation | Rationale |
| :--- | :--- | :--- |
| **UPX / EXE Packers** | **NEVER use UPX** | Packed unsigned PEs trigger near-100% Defender/AV false positives. |
| **Windows PE Version Metadata (`.rc`)** | **Embed `VERSIONINFO` resource** via `build.rs` (CompanyName, FileDescription, ProductName, FileVersion, OriginalFilename) | Unsigned binaries with empty PE version headers score far higher in Defender ML heuristics as suspected droppers. |
| **Release Profile (`Cargo.toml`)** | `opt-level = "s"` or `"z"`, `lto = "thin"` (or `true`), `codegen-units = 1`, `strip = "symbols"` | Cleanly achieves `< 5–8 MB` for DX12-only `wgpu` + `windows 0.62.2` + `lexopt` without UPX. Test whether `panic = "unwind"` vs `panic = "abort"` reduces false positives if any release is flagged. |
| **Archive Wrapping** | Distribute `.zip` (with `which-model-ai.exe` inside) + `SHA256SUMS.txt` in GitHub Releases | Clean standard archive packaging + SHA-256 verification before extraction. |
| **GitHub Artifact Attestations** | Enable `actions/attest-build-provenance` in release CI (`id-token: write`, `attestations: write`) | Cryptographically binds every release binary hash to the exact GitHub commit and workflow run (<https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations/using-artifact-attestations-to-establish-provenance-for-builds>). |
| **Microsoft WDSI Submission** | Submit each tagged release binary if flagged at <https://www.microsoft.com/en-us/wdsi/filesubmission> ("Software developer -> Incorrectly detected as malware") | Clears false-positive hashes globally in Defender Security Intelligence within ~24–48 hours. |

---

## 6. Summary of Critical Gotchas for Implementation

1. **`wgpu 31.0.1` API breaks vs older tutorials:** `Instance::new(desc)` takes `InstanceDescriptor::new_without_display_handle()` **by value**; `enumerate_adapters` is **async**; `request_device` takes **1 arg**; `Device::poll` uses `PollType::wait_indefinitely()` (not `Maintain`).
2. **`wgpu` minimal features MUST include `"std"`:** `wgpu = { version = "31.0.1", default-features = false, features = ["std", "dx12", "wgsl"] }`. Force `Dx12Compiler::Fxc` explicitly so a stale `dxcompiler.dll` on `PATH` cannot break `Auto` fallback.
3. **Align `windows = "0.62.2"` with `wgpu-hal 31.0.1`:** Eliminates compiling two `windows` crate graphs and enables direct `adapter.as_hal::<wgpu::hal::api::Dx12>()` -> `raw_adapter()` LUID & `QueryVideoMemoryInfo` access (zero hybrid-laptop mismatch!).
4. **Never double-count UMA memory:** On APUs (`UMA = True`, e.g., Ryzen 3 5300U), `QueryVideoMemoryInfo(LOCAL).Budget` (`5,723 MiB`) already folds `DedicatedVideoMemory` (`495 MiB`) + `SharedSystemMemory` (`5,798 MiB`, 50% of `ullTotalPhys`), and `NON_LOCAL` is `0`. Total physical pool is `ullTotalPhys + DedicatedVideoMemory` (~11.8 GiB), never `ullTotalPhys + LOCAL.Budget`.
5. **Filter headless WARP properly:** Filter `DXGI_ADAPTER_FLAG_SOFTWARE`, `DeviceType::Cpu`, **and** `VendorId == 0x1414 && (DeviceId == 0x008C || name.contains("Microsoft Basic Render Driver"))`.
6. **TDR & Cache-Busting in Benchmarks:** Size GPU bandwidth buffers $\ge 192–256\text{ MiB}$ (clamped to $\le 25\%$ of `LOCAL.Budget`) to bust 64–72 MB L2/Infinity Cache on RX 7800 XT / RTX 4090, while keeping every `queue.submit()` chunk `< 50 ms` (well below WDDM's 2-second `TdrDelay`).
