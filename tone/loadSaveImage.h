#ifndef LOADSAVEIMAGE_H__
#define LOADSAVEIMAGE_H__

#include <cuda_runtime.h>  //for uchar4

#include <string>

void loadImageHDR(std::string const& filename, float** imagePtr, size_t* numRows, size_t* numCols);

void loadImageRGBA(std::string const& filename, uchar4** imagePtr, size_t* numRows, size_t* numCols);

void saveImageRGBA(uchar4 const* const image, size_t const numRows, size_t const numCols, std::string const& output_file);

void saveImageHDR(float const* const image, size_t const numRows, size_t const numCols, std::string const& output_file);

#endif
