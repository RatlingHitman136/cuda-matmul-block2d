CC := nvcc
CFLAGS := -o main -lcublas
TARGET := main
SOURCE := main.cu

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) $(SOURCE)

clean:
	rm -f $(TARGET)

.PHONY: all clean
