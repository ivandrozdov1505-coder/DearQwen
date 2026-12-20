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
	rm -f libdearqwen.so tests/math-test
.PHONY: test clean
