import argparse
import struct
import sys

SCALAR_FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
INTEGER_TYPES = {0, 1, 2, 3, 4, 5, 10, 11}
STRING_TYPE, ARRAY_TYPE = 8, 9
GGUF_MAGIC = b"GGUF"


def read_exact(handle, size):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("the GGUF header ends early")
    return data


def skip_value(handle, value_type):
    if value_type in SCALAR_FORMATS:
        handle.seek(struct.calcsize(SCALAR_FORMATS[value_type]), 1)
    elif value_type == STRING_TYPE:
        handle.seek(struct.unpack("<Q", read_exact(handle, 8))[0], 1)
    elif value_type == ARRAY_TYPE:
        element_type, count = struct.unpack("<IQ", read_exact(handle, 12))
        if element_type in SCALAR_FORMATS:
            handle.seek(struct.calcsize(SCALAR_FORMATS[element_type]) * count, 1)
        else:
            for _ in range(count):
                skip_value(handle, element_type)
    else:
        raise ValueError(f"unknown GGUF value type {value_type}")


def integer_value_offsets(path, wanted):
    """The byte offset and type of every wanted integer metadata value of one GGUF file."""
    found = {}
    with open(path, "rb") as handle:
        if read_exact(handle, 4) != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file")
        version, _tensors, count = struct.unpack("<IQQ", read_exact(handle, 20))
        if version != 3:
            raise ValueError(f"{path} is GGUF version {version}, this tool handles 3")
        for _ in range(count):
            key = read_exact(handle, struct.unpack("<Q", read_exact(handle, 8))[0]).decode("utf-8")
            value_type = struct.unpack("<I", read_exact(handle, 4))[0]
            if key in wanted:
                if value_type not in INTEGER_TYPES:
                    raise ValueError(f"{key} in {path} is not an integer (type {value_type})")
                found[key] = (handle.tell(), value_type)
            skip_value(handle, value_type)
    return found


def patch(path, values):
    """Overwrites integer metadata values in place; the values keep their width, so nothing in the file moves."""
    offsets = integer_value_offsets(path, set(values))
    missing = sorted(set(values) - set(offsets))
    if missing:
        raise ValueError(f"{path} has no integer key {', '.join(missing)}")
    packed = {}
    for key, number in values.items():
        try:
            packed[key] = struct.pack(SCALAR_FORMATS[offsets[key][1]], number)
        except struct.error as error:
            raise ValueError(f"{path}: {key}={number} does not fit the field: {error}") from error
    with open(path, "r+b") as handle:
        for key, number in values.items():
            offset, value_type = offsets[key]
            fmt = SCALAR_FORMATS[value_type]
            handle.seek(offset)
            old = struct.unpack(fmt, read_exact(handle, struct.calcsize(fmt)))[0]
            handle.seek(offset)
            handle.write(packed[key])
            print(f"{path}: {key} {old} -> {number}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Overwrite integer metadata values of GGUF files in place (for example split.count of a shard whose "
                                                 "missing neighbours are not needed).")
    parser.add_argument("files", nargs="+", metavar="FILE")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=INT", required=True)
    args = parser.parse_args(argv)
    values = {}
    for item in args.set:
        key, _, text = item.partition("=")
        values[key] = int(text)
    for path in args.files:
        patch(path, values)
    return 0


if __name__ == "__main__":
    sys.exit(main())
