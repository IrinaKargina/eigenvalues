CC = gcc
CFLAGS = -O3 -march=native -Wall -Wextra 
LDFLAGS = -pthread -lm

TARGET = a.out
OBJS = main.o matrix.o solve.o

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS)

main.o: main.c matrix.h solve.h
	$(CC) $(CFLAGS) -c main.c

matrix.o: matrix.c matrix.h
	$(CC) $(CFLAGS) -c matrix.c

solve.o: solve.c solve.h
	$(CC) $(CFLAGS) -c solve.c

clean:
	rm -f $(OBJS) $(TARGET)
	

