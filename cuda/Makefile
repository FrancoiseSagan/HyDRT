NVCC ?= nvcc
ARCH ?= sm_120
NVCCFLAGS ?= -O3 -arch=$(ARCH) --shared -Xcompiler -fPIC

TARGET := libdrt_gpu.so
SRC := drt_gpu_engine.cu
HDR := drt_gpu_api.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRC)

clean:
	rm -f $(TARGET)
