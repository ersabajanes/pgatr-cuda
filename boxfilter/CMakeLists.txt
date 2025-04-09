file(GLOB_RECURSE SOURCES *.c *.cc *.cpp *.cu)
file(GLOB_RECURSE HEADERS *.h *.hh *.hpp *.hu)

add_executable(boxfilter ${SOURCES} ${HEADERS})
target_compile_options(
  boxfilter
  PRIVATE
    -Wall
    -Wextra
    # -Wpedantic
)
target_link_libraries(
  boxfilter
  PRIVATE
    CUDA::cudart
    opencv_core
    opencv_imgproc
    opencv_highgui
)
