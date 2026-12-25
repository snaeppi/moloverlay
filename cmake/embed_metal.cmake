file(READ "${INPUT}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
get_filename_component(output_dir "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${output_dir}")
file(WRITE "${OUTPUT}"
  "static constexpr unsigned char kKernelSourceBytes[] = {\n${bytes}0x00\n};\n"
  "static const char *const kKernelSource = reinterpret_cast<const char *>(kKernelSourceBytes);\n"
)
