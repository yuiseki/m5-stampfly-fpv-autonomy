CFLAGS = -std=c11 -Wall -Wextra -Werror -O1 -g
test_protocol: test_protocol.c ../sfa_link.h
	$(CC) $(CFLAGS) -o $@ test_protocol.c
test: test_protocol
	./test_protocol
golden: test_protocol
	./test_protocol --golden > golden.txt
.PHONY: test golden
