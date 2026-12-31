CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -D_POSIX_C_SOURCE=199309L

build/policy_bench: c/policy_bench.c c/cartpole.h c/dqn_weights.h c/student_weights.h c/test_states.h
	mkdir -p build
	$(CC) $(CFLAGS) c/policy_bench.c -o $@ -lm

bench: build/policy_bench
	./build/policy_bench

models:
	python python/train_dqn.py
	python python/distill.py
	python python/export_to_c.py

clean:
	rm -rf build

.PHONY: bench models clean
