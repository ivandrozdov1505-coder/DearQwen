CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -fopenmp -fPIC -ffp-contract=fast
ifeq ($(shell uname -m),aarch64)
CXXFLAGS += -march=armv8.2-a+dotprod+fp16
endif
libdearqwen.so: src/dearqwen.cpp src/nnapi.hpp src/math.hpp src/opencl.hpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $< -ldl
test: libdearqwen.so
	$(CXX) $(CXXFLAGS) tests/math.cpp -o tests/math-test
	./tests/math-test
	python3 -m unittest discover -s tests -v
clean:
	rm -f libdearqwen.so tests/math-test tests/check_vk src/q8.inc src/q8.inc.tmp libdearqwen.new.so
.PHONY: test clean

.PHONY: vulkan
VKFLAGS = $(CXXFLAGS) -DDEARQWEN_VULKAN
VKLIBS ?= -lvulkan -ldl
vulkan: src/q8.inc
	$(CXX) $(VKFLAGS) tests/check_vk.cpp -o tests/check_vk $(VKLIBS)
	./tests/check_vk
	$(CXX) $(VKFLAGS) -shared src/dearqwen.cpp -o libdearqwen.new.so $(VKLIBS)
	python3 -c 'import ctypes; ctypes.CDLL("./libdearqwen.new.so").sq_step'
	mv -f libdearqwen.new.so libdearqwen.so
src/q8.inc: src/q8.comp
	glslc -c --target-env=vulkan1.0 -O -mfmt=c $< -o $@.tmp
	mv -f $@.tmp $@
