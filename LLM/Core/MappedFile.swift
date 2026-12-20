import Foundation

final class MappedFile {

    let base: UnsafeRawPointer
    let size: Int
    private let fd: Int32

    init(path: String, failed: (String) -> any Error) throws {
        let opened = open(path, O_RDONLY)
        var st = stat()
        var pages: UnsafeMutableRawPointer? = nil
        var failure = ""
        if opened < 0 {
            failure = "open \(path)"
        } else if fstat(opened, &st) != 0 {
            failure = "fstat \(path)"
        } else {
            pages = mmap(nil, Int(st.st_size), PROT_READ, MAP_PRIVATE,
                         opened, 0)
            if pages == nil || pages == MAP_FAILED {
                pages = nil
                failure = "mmap \(path)"
            }
        }
        if let pages {
            fd = opened
            size = Int(st.st_size)
            base = UnsafeRawPointer(pages)
        } else {
            if opened >= 0 { close(opened) }
            throw failed(failure)
        }
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: base), size)
        close(fd)
    }
}
