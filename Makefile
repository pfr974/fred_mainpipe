.PHONY: all build run test clean

all: build

build:
	docker build -t mainpipe .

# run on 10k docs
run: build
	mkdir -p output
	docker run --rm -it -v $(shell pwd)/output:/app/output -e DOC_COUNT=10000 mainpipe

# run 10 docs test
test: build
	mkdir -p output
	docker run --rm -it -v $(shell pwd)/output:/app/output -e DOC_COUNT=10 mainpipe

# clean up
clean:
	rm -rf output/