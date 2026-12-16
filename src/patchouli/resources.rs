//! Operating-system resource measurements for experiment reports.

/// Returns the current process' peak resident working set in bytes when the
/// operating system exposes a high-water measurement.
///
/// The value is process-wide and covers every phase performed by this process.
/// It must not be interpreted as memory used by one search method or algorithm.
/// Unsupported platforms and measurement failures return `None`.
pub fn process_peak_working_set_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        windows_peak_working_set_bytes()
    }

    #[cfg(target_os = "linux")]
    {
        linux_peak_resident_set_bytes()
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Returns the cumulative CPU time consumed by the calling thread, in seconds.
/// Unsupported platforms and measurement failures return `None`.
pub fn current_thread_cpu_time_seconds() -> Option<f64> {
    #[cfg(windows)]
    {
        windows_thread_cpu_time_seconds()
    }

    #[cfg(target_os = "linux")]
    {
        linux_cpu_time_seconds(CLOCK_THREAD_CPUTIME_ID)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

/// Returns cumulative CPU time consumed by the current process, in seconds.
/// Unsupported platforms and measurement failures return `None`.
pub fn process_cpu_time_seconds() -> Option<f64> {
    #[cfg(windows)]
    {
        windows_process_cpu_time_seconds()
    }

    #[cfg(target_os = "linux")]
    {
        linux_cpu_time_seconds(CLOCK_PROCESS_CPUTIME_ID)
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct FileTime {
    low_date_time: u32,
    high_date_time: u32,
}

#[cfg(windows)]
impl FileTime {
    fn as_seconds(&self) -> f64 {
        let ticks = (u64::from(self.high_date_time) << 32) | u64::from(self.low_date_time);
        ticks as f64 / 10_000_000.0
    }
}

#[cfg(windows)]
fn windows_thread_cpu_time_seconds() -> Option<f64> {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadTimes(
            thread: *mut c_void,
            creation_time: *mut FileTime,
            exit_time: *mut FileTime,
            kernel_time: *mut FileTime,
            user_time: *mut FileTime,
        ) -> i32;
    }

    let mut creation_time = FileTime::default();
    let mut exit_time = FileTime::default();
    let mut kernel_time = FileTime::default();
    let mut user_time = FileTime::default();
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for the calling
    // thread. All FILETIME pointers refer to writable, correctly laid out values.
    let succeeded = unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut creation_time,
            &mut exit_time,
            &mut kernel_time,
            &mut user_time,
        )
    };
    (succeeded != 0).then(|| kernel_time.as_seconds() + user_time.as_seconds())
}

#[cfg(windows)]
fn windows_process_cpu_time_seconds() -> Option<f64> {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            creation_time: *mut FileTime,
            exit_time: *mut FileTime,
            kernel_time: *mut FileTime,
            user_time: *mut FileTime,
        ) -> i32;
    }

    let mut creation_time = FileTime::default();
    let mut exit_time = FileTime::default();
    let mut kernel_time = FileTime::default();
    let mut user_time = FileTime::default();
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle for this process.
    // All FILETIME pointers refer to writable, correctly laid out values.
    let succeeded = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation_time,
            &mut exit_time,
            &mut kernel_time,
            &mut user_time,
        )
    };
    (succeeded != 0).then(|| kernel_time.as_seconds() + user_time.as_seconds())
}

#[cfg(target_os = "linux")]
const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
#[cfg(target_os = "linux")]
const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

#[cfg(target_os = "linux")]
#[repr(C)]
struct Timespec {
    tv_sec: std::ffi::c_long,
    tv_nsec: std::ffi::c_long,
}

#[cfg(target_os = "linux")]
fn linux_cpu_time_seconds(clock_id: i32) -> Option<f64> {
    unsafe extern "C" {
        fn clock_gettime(clock_id: i32, time: *mut Timespec) -> i32;
    }

    let mut time = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` points to a writable timespec value and clock_id is one of
    // Linux's documented process or thread CPU clocks.
    let succeeded = unsafe { clock_gettime(clock_id, &mut time) };
    if succeeded != 0 {
        return None;
    }
    timespec_to_seconds(time.tv_sec as i64, time.tv_nsec as i64)
}

#[cfg(target_os = "linux")]
fn timespec_to_seconds(seconds: i64, nanoseconds: i64) -> Option<f64> {
    if seconds < 0 || !(0..1_000_000_000).contains(&nanoseconds) {
        return None;
    }
    Some(seconds as f64 + nanoseconds as f64 / 1_000_000_000.0)
}

#[cfg(windows)]
fn windows_peak_working_set_bytes() -> Option<u64> {
    use std::ffi::c_void;
    use std::mem::size_of;

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            size: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        ..ProcessMemoryCounters::default()
    };
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle for this process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: `counters` is a writable struct with the documented layout and
    // `cb` is initialized to its size. The pseudo-handle belongs to this process.
    let succeeded = unsafe { GetProcessMemoryInfo(process, &mut counters, counters.cb) };
    (succeeded != 0).then_some(counters.peak_working_set_size as u64)
}

#[cfg(target_os = "linux")]
fn linux_peak_resident_set_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let peak_kib = parse_linux_peak_rss_kib(&status)?;
    peak_kib.checked_mul(1024)
}

#[cfg(target_os = "linux")]
fn parse_linux_peak_rss_kib(status: &str) -> Option<u64> {
    let value = status.lines().find_map(|line| {
        let rest = line.strip_prefix("VmHWM:")?;
        let mut fields = rest.split_whitespace();
        let kib = fields.next()?.parse::<u64>().ok()?;
        (fields.next() == Some("kB")).then_some(kib)
    })?;
    Some(value)
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    #[test]
    fn converts_and_validates_linux_cpu_timespec_values() {
        assert_eq!(super::timespec_to_seconds(12, 250_000_000), Some(12.25));
        assert_eq!(super::timespec_to_seconds(-1, 0), None);
        assert_eq!(super::timespec_to_seconds(1, -1), None);
        assert_eq!(super::timespec_to_seconds(1, 1_000_000_000), None);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn reports_advancing_thread_and_process_cpu_clocks() {
        let thread_before = super::current_thread_cpu_time_seconds().unwrap();
        let process_before = super::process_cpu_time_seconds().unwrap();
        let mut accumulator = 0_u64;
        let started = std::time::Instant::now();
        while started.elapsed() < std::time::Duration::from_millis(100) {
            accumulator = accumulator.wrapping_add(0x9E37_79B9);
            std::hint::black_box(accumulator);
        }
        let thread_after = super::current_thread_cpu_time_seconds().unwrap();
        let process_after = super::process_cpu_time_seconds().unwrap();

        assert!(thread_after > thread_before);
        assert!(process_after > process_before);
    }

    #[cfg(windows)]
    #[test]
    fn converts_windows_filetime_ticks_to_seconds() {
        let time = super::FileTime {
            low_date_time: 10_000_000,
            high_date_time: 0,
        };
        assert_eq!(time.as_seconds(), 1.0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parses_linux_high_water_rss_in_kibibytes() {
        assert_eq!(
            super::parse_linux_peak_rss_kib("Name:\ttest\nVmHWM:\t2048 kB\n"),
            Some(2048)
        );
        assert_eq!(super::parse_linux_peak_rss_kib("Name:\ttest\n"), None);
        assert_eq!(super::parse_linux_peak_rss_kib("VmHWM: invalid kB"), None);
    }

    #[cfg(any(windows, target_os = "linux"))]
    #[test]
    fn reports_a_positive_process_high_water_measurement() {
        let bytes = super::process_peak_working_set_bytes();
        assert!(bytes.is_some_and(|value| value > 0));
    }
}
