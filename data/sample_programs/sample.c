#include <stdio.h>
#include <string.h>

int main(void) {
    char message[] = "Reverse Engineering";

    printf("%s\n", message);

    if (strlen(message) > 10) {
        printf("Long message\n");
    }

    return 0;
}