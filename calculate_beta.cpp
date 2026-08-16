#include <iostream>
#include <string>
#include <gmp.h>

using namespace std;

int main() {
    // Declare variables for our large numbers
    mpz_t p, alpha, x, beta;
    
    // Initialize the GMP variables
    mpz_inits(p, alpha, x, beta, NULL);

    // Buffers to read user input
    char p_str[4096];
    char alpha_str[4096];
    char x_str[4096];

    // Get input from the user
    cout << "Enter the prime p: ";
    cin >> p_str;

    cout << "Enter the generator alpha: ";
    cin >> alpha_str;

    cout << "Enter the secret exponent x: ";
    cin >> x_str;

    // Convert the input strings to GMP integers (base 10)
    mpz_set_str(p, p_str, 10);
    mpz_set_str(alpha, alpha_str, 10);
    mpz_set_str(x, x_str, 10);

    // Calculate beta = (alpha^x) mod p
    // This is the GMP function for modular exponentiation
    mpz_powm(beta, alpha, x, p);

    // Print the result
    cout << "\n-------------------------" << endl;
    cout << "Beta is: ";
    mpz_out_str(stdout, 10, beta);
    cout << "\n-------------------------" << endl;

    // Clean up memory used by GMP
    mpz_clears(p, alpha, x, beta, NULL);

    return 0;
}