file(GLOB_RECURSE SOURCES *.c *.cc *.cpp *.cu)
file(GLOB_RECURSE HEADERS *.h *.hh *.hpp *.hu)

add_executable(tone ${SOURCES} ${HEADERS})
target_compile_options(
  tone
  PRIVATE
    -Wall
    -Wextra
    # -Wpedantic
)
target_link_libraries(
  tone
  PRIVATE
    CUDA::cudart
    opencv_core
    opencv_imgproc
    opencv_highgui
)
