NVCC = nvcc
TARGET = image_processor
SOURCE = main.cu
FLAGS = -O2 -std=c++17

all:
	$(NVCC) $(FLAGS) $(SOURCE) -o $(TARGET)

run: all
	./$(TARGET) ppm_images output_images

clean:
	rm -f $(TARGET)
