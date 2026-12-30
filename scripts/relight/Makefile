# Optional renderer-independent mesh and material export. Run from the checkout root.
NVCC ?= nvcc
CUDA_ARCH ?= native
OUT := build/relight
SRC := src/cuda/relight
SFM := third_party/FlashSfM/csrc
CXXFLAGS := -O3 -std=c++17 -fPIC -MMD -MP
CUDAFLAGS := -O3 -std=c++17 --use_fast_math -lineinfo -Xcompiler=-fPIC,-Wall \
             -arch=$(CUDA_ARCH) -MMD -MP
OBJECTS := $(patsubst $(SRC)/%.cu,$(OUT)/%.o,$(wildcard $(SRC)/*.cu)) $(OUT)/unwrap.o
CAMERAS := $(patsubst $(SFM)/%.cu,$(OUT)/sfm_%.o,$(wildcard $(SFM)/*.cu)) $(OUT)/sfm_ra.o

.PHONY: all
.DELETE_ON_ERROR:
all: $(OUT)/librelight.so $(OUT)/libflashsfm.so

$(OUT):
	mkdir -p $@

$(OUT)/librelight.so: $(OBJECTS)
	$(NVCC) --shared $^ -lnvjpeg -o $@.tmp
	mv $@.tmp $@

$(OUT)/libflashsfm.so: $(CAMERAS)
	$(NVCC) --shared $^ -o $@.tmp
	mv $@.tmp $@

$(OUT)/%.o: $(SRC)/%.cu scripts/relight/Makefile | $(OUT)
	$(NVCC) $(CUDAFLAGS) -c $< -o $@

$(OUT)/unwrap.o: $(SRC)/unwrap.cpp scripts/relight/Makefile | $(OUT)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT)/sfm_%.o: $(SFM)/%.cu scripts/relight/Makefile | $(OUT)
	$(NVCC) $(CUDAFLAGS) -diag-suppress 177 -Xcompiler=-march=native -c $< -o $@

$(OUT)/sfm_ra.o: $(SFM)/ra.cpp scripts/relight/Makefile | $(OUT)
	$(CXX) $(CXXFLAGS) -march=native -ffast-math -fopenmp-simd -c $< -o $@

-include $(OBJECTS:.o=.d) $(CAMERAS:.o=.d)
