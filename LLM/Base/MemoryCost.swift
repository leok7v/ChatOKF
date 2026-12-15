import Foundation

public struct MemoryCost: Equatable, Sendable {
    public let row: Int
    public let fixed: Int

    public static let idle = 4
    public static let held = 4

    public init(row: Int, fixed: Int) {
        self.row = row
        self.fixed = fixed
    }

    public func most(_ spare: Int) -> Int {
        row > 0 ? max(0, spare - fixed) / row : .max
    }

    public static func reserve(_ ram: Int, ceiling: Int) -> Int {
        min(ceiling, ram / MemoryCost.held)
    }

    public static func spare(ram: Int, file: Int, reserve: Int) -> Int {
        let free = max(0, ram - file - reserve)
        return free - free / MemoryCost.idle
    }

    public static func spare(ram: Int, file: Int) -> Int {
        spare(ram: ram, file: file,
              reserve: reserve(ram, ceiling: Reserve.ceiling))
    }
}

public enum Machine {

    @TaskLocal static var assumed: Int?

    public static var memory: Int {
        assumed ?? Int(ProcessInfo.processInfo.physicalMemory)
    }

    public static func gigabytes(of bytes: Int) -> Int {
        (bytes + (1 << 29)) >> 30
    }

    public static var gigabytes: Int { gigabytes(of: memory) }

    public static var left: Int { Reserve.left() }

    public static func task() -> task_vm_info_data_t? {
        var info = task_vm_info_data_t()
        let info_data = MemoryLayout<task_vm_info_data_t>.size
        let natural = MemoryLayout<natural_t>.size
        var count = mach_msg_type_number_t(info_data / natural)
        let n = Int(count)
        let ok = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: n) { q in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), q,
                          &count)
            }
        }
        return ok == KERN_SUCCESS ? info : nil
    }

    public static var footprint: Int {
        Int(task()?.phys_footprint ?? 0)
    }

    public static func pages() -> (wired: UInt64, free: UInt64) {
        var info = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size
                / MemoryLayout<integer_t>.size)
        let n = Int(count)
        let ok = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: n) { q in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, q, &count)
            }
        }
        let page = UInt64(getpagesize())
        return ok == KERN_SUCCESS
            ? (UInt64(info.wire_count) * page, UInt64(info.free_count) * page)
            : (0, 0)
    }
}
