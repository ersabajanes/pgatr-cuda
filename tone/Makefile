NVCC=nvcc
CXX=clang++

###################################
# These are the default install   #
# locations on most linux distros #
###################################

OPENCV_PATH=/workspaces/tone-alumnos/opencv-4.11.0
OPENCV_LIBPATH=$(OPENCV_PATH)/lib
OPENCV_INCLUDEPATH=$(OPENCV_PATH)/include/opencv4

###################################################
# On Macs the default install locations are below #
###################################################

#OPENCV_LIBPATH=/usr/local/lib
#OPENCV_INCLUDEPATH=/usr/local/include

OPENCV_LIBS=-lopencv_core -lopencv_imgproc -lopencv_highgui

CUDA_INCLUDEPATH=/usr/local/cuda/include
CUDA_LIBPATH=/usr/local/cuda/lib

######################################################
# On Macs the default install locations are below    #
# ####################################################

#CUDA_INCLUDEPATH=/usr/local/cuda/include
#CUDA_LIBPATH=/usr/local/cuda/lib

NVCC_OPTS=-O3 -arch=sm_52 -Xcompiler -Wall -Xcompiler -Wextra -m64
CXX_OPTS=-O3 -Wall -Wextra -m64

student: main.o funcHDR.o tonemapping.o loadSaveImage.o Makefile
	$(NVCC) -o tone main.o funcHDR.o tonemapping.o loadSaveImage.o -L $(OPENCV_LIBPATH) $(OPENCV_LIBS) $(NVCC_OPTS)

main.o: main.cpp timer.h
	$(CXX) -c main.cpp $(CXX_OPTS) -I $(CUDA_INCLUDEPATH) -I $(OPENCV_INCLUDEPATH)

tonemapping.o: tonemapping.cu loadSaveImage.h
	$(NVCC) -c tonemapping.cu -I $(OPENCV_INCLUDEPATH) $(NVCC_OPTS)

loadSaveImage.o: loadSaveImage.cpp loadSaveImage.h
	$(CXX) -c loadSaveImage.cpp -I $(OPENCV_INCLUDEPATH) $(CXX_OPTS) -I $(CUDA_INCLUDEPATH)

funcHDR.o: funcHDR.cu
	$(NVCC) -c funcHDR.cu $(NVCC_OPTS)

clean:
	rm -f *.o tone
