CXXFLAGS = -std=c++17 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined
test_link_core: test_link_core.cpp ../link_core.cpp ../link_core.hpp ../../../protocol/sfa_link.h
	$(CXX) $(CXXFLAGS) -o $@ test_link_core.cpp ../link_core.cpp
test_battery_mute: test_battery_mute.cpp ../battery_mute.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_battery_mute.cpp
test_raw_accum: test_raw_accum.cpp ../raw_accum.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_raw_accum.cpp
test: test_link_core test_battery_mute test_raw_accum
	./test_link_core
	./test_battery_mute
	./test_raw_accum
.PHONY: test
