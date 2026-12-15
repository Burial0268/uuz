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
