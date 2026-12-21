CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -pthread -fPIC -ffp-contract=fast
EXTRA_OBJS =
CORE_HEADERS = src/dearqwen.cpp src/nnapi.hpp src/math.hpp src/opencl.hpp src/cpu_features.hpp src/threadpool.hpp src/sysmon.hpp src/attention_opt.hpp src/inkling2.hpp
SHADERS = src/shaders/q8_matvec.comp src/shaders/q2_matvec.comp src/shaders/q8_gemm.comp src/shaders/q2_gemm.comp src/shaders/fused_ops.comp

ifeq ($(shell uname -m),aarch64)
CXXFLAGS += -march=armv8.2-a+dotprod+fp16
I8MM_OK := $(shell echo 'int main(){}' | $(CXX) -x c++ -march=armv8.2-a+dotprod+fp16+i8mm -c - -o /dev/null 2>/dev/null && echo 1)
ifeq ($(I8MM_OK),1)
CXXFLAGS += -DDEARQWEN_HAVE_I8MM
EXTRA_OBJS += src/cpu_i8mm.o
src/cpu_i8mm.o: src/cpu_i8mm.cpp
	$(CXX) -O3 -std=c++20 -fPIC -ffp-contract=fast -march=armv8.2-a+dotprod+fp16+i8mm -c $< -o $@
endif
endif

libdearqwen.so: $(CORE_HEADERS) $(EXTRA_OBJS)
	$(CXX) $(CXXFLAGS) -shared -o $@ src/dearqwen.cpp $(EXTRA_OBJS) -ldl

test: libdearqwen.so
	$(CXX) $(CXXFLAGS) tests/math.cpp -o tests/math-test $(EXTRA_OBJS)
	./tests/math-test
	python3 -m unittest discover -s tests -v

clean:
	rm -f libdearqwen.so tests/math-test tests/check_vk src/q8.inc src/q8.inc.tmp src/shaders_spv.inc src/cpu_i8mm.o libdearqwen.new.so

.PHONY: test clean vulkan

VKFLAGS = $(CXXFLAGS) -DDEARQWEN_VULKAN
VKLIBS ?= -lvulkan -ldl

src/shaders_spv.inc: $(SHADERS) build_shader.py
	python3 build_shader.py --bundle src/shaders $@

src/q8.inc: src/q8.comp build_shader.py
	python3 build_shader.py $< $@

vulkan: src/shaders_spv.inc $(EXTRA_OBJS)
	$(CXX) $(VKFLAGS) tests/check_vk.cpp $(EXTRA_OBJS) -o tests/check_vk $(VKLIBS)
	./tests/check_vk
	$(CXX) $(VKFLAGS) -shared src/dearqwen.cpp $(EXTRA_OBJS) -o libdearqwen.new.so $(VKLIBS)
	python3 -c 'import ctypes; ctypes.CDLL("./libdearqwen.new.so").sq_prefill'
	mv -f libdearqwen.new.so libdearqwen.so
