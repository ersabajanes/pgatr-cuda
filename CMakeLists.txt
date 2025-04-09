cmake_minimum_required(VERSION 3.28)
project(pgatr LANGUAGES C CXX CUDA)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

find_package(CUDAToolkit REQUIRED)
if (MSVC)
  FetchContent_Declare(
    OpenCV
    URL https://github.com/opencv/opencv/releases/download/4.11.0/opencv-4.11.0-windows.exe
    DOWNLOAD_EXTRACT_TIMESTAMP true
  )
  FetchContent_MakeAvailable(OpenCV)
  find_package(
    OpenCV
    REQUIRED
    COMPONENTS core imgproc highgui
    PATHS ${opencv_SOURCE_DIR}/build/x64/vc16/lib/
  )
else()
  find_package(
    OpenCV
    REQUIRED
    COMPONENTS core imgproc highgui
  )
endif()

# add_subdirectory(tone)
add_subdirectory(boxfilter)
