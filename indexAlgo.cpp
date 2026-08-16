// problem has three phases:
// Phase 1:
//      1) Safe prime generation
//      2) generator finding
// phase 2:
//      3) base generation
//      4) relation collection
//      5) linear algebra solver
// phase 3:
//      6) parallelization
//      7) final integration

#include <iostream>
#include <string>
#include <gmp.h>
#include <vector>
#include <cmath>
#include <bits/stdc++.h>
#include <map>
#include <set>
#include <mpi.h>
#include <chrono>
using namespace std;

// A structure to hold a successful relation
struct Relation {
    mpz_t k;
    vector<int> exponents;
    Relation() { mpz_init(k); }
    ~Relation() { mpz_clear(k); }
    Relation(const Relation& other) {
        mpz_init(k);
        mpz_set(k, other.k);
        exponents = other.exponents;
    }
    Relation& operator=(const Relation& other) {
        if (this != &other) {
            mpz_set(k, other.k);
            exponents = other.exponents;
        }
        return *this;
    }
};

struct BetaRelation {
    mpz_t s;
    vector<int> exponents;
    BetaRelation() {
        mpz_init(s);
    }
    ~BetaRelation() {
        mpz_clear(s);
    }
};

// This function tries to factor a number 'a' over the factor base.
// If 'a' is smooth, it returns the vector of exponents.
// If not, it returns an empty vector.
vector<int> get_exponent_vector(mpz_t a, const vector<int>& factor_base, mpz_t temp) {
    vector<int> exponents(factor_base.size(), 0);
    mpz_set(temp, a);

    for (int i = 0; i < factor_base.size(); i++) {
        int prime = factor_base[i];
        int cnt = 0;

        // Keep dividing by the prime as long as possible
        while (mpz_divisible_ui_p(temp, prime)) {
            cnt++;
            mpz_divexact_ui(temp, temp, prime);
        }
        exponents[i] = cnt;
    }

    // Check if we are left with 1 after dividing out all factors
    if (mpz_cmp_ui(temp, 1) == 0) {
        // Success! The number was smooth.
        return exponents;
    } else {
        // Failure, the number was not smooth.
        return {}; // Return an empty vector to signal failure
    }
}

// Sieve to generate primes up to n
vector<int> sieve_of_eratosthenes(int n) {
    vector<bool> primes(n + 1, true);
    primes[0] = primes[1] = false;

    for (int i = 2; i * i <= n; i++) {
        if (primes[i]) {
            int j = i * i;
            while (j < n + 1) {
                primes[j] = false;
                j += i;
            }
        }
    }

    vector<int> ans;
    for (int i = 2; i < n + 1; i++) {
        if (primes[i]) {
            ans.push_back(i);
        }
    }
    return ans;
}

// generation of safe prime
void random_safe_prime(mpz_t p, int n) {
    cout << "Searching for a safe prime of length " << n << " bits..." << endl;
    mpz_t q;
    mpz_init(q);

    gmp_randstate_t random;
    gmp_randinit_default(random);
    // Seed the random number generator with the current time to ensure different results each run.
    gmp_randseed_ui(random, time(NULL));
    
    while (true) {
        // p=2q+1, find q and then check if p is prime (q = n-1 bits)
        mpz_urandomb(q, random, n - 1);
        // prime next to q:
        mpz_nextprime(q, q);

        // find p and check if prime
        mpz_mul_ui(p, q, 2);
        mpz_add_ui(p, p, 1);

        // check using 25 numbers for better accuracy
        if (mpz_probab_prime_p(p, 25)) {
            break; // p is our prime
        }
    }

    // clean memory
    mpz_clear(q);
    gmp_randclear(random);
}

// step-2, find generator in the group Z*p;
// p = 2q+1, so order of grp = 2q, so element with order 2q is our generator
void find_generators(const mpz_t p, int cnt, vector<string>& generator_strings) {
    mpz_t q;
    mpz_init(q);
    mpz_sub_ui(q, p, 1);
    mpz_div_ui(q, q, 2);

    mpz_t g; // generator
    mpz_init(g);

    mpz_t res;
    mpz_init(res);

    gmp_randstate_t random;
    gmp_randinit_default(random);
    gmp_randseed_ui(random, time(NULL));

    int find_cnt = 0;
    while (find_cnt < cnt) {
        // pick a random g and check if it is a generator
        mpz_urandomm(g, random, p);
        if (mpz_cmp_ui(g, 0) == 0 || mpz_cmp_ui(g, 1) == 0) {
            continue;
        }

        // Check condition 1: g^2 mod p != 1
        mpz_powm_ui(res, g, 2, p);
        if (mpz_cmp_ui(res, 1) == 0) {
            continue;
        }

        // Check condition 2: g^q mod p != 1
        mpz_powm(res, g, q, p);
        if (mpz_cmp_ui(res, 1) == 0) {
            continue;
        }

        // If we reach here, 'g' is a generator
        char* g_str = mpz_get_str(NULL, 10, g);
        generator_strings.push_back(string(g_str));
        free(g_str);

        find_cnt++;
    }

    // Clean up memory
    mpz_clears(q, g, res, NULL);
    gmp_randclear(random);
}

// select factor base
void factor_base(int n, vector<int>& ans) {
    ans = sieve_of_eratosthenes(n);
    cout << "\nThe following is the factor base:" << endl;
    for (int i = 0; i < ans.size(); i++) {
        cout << ans[i] << " ";
    }
    cout << endl;
}

// relation generation using MPI parallelization
vector<Relation> collect_relations(int world_rank, int world_size, const mpz_t p, const mpz_t g, const vector<int>& FB) {
    if (world_rank == 0) {
        // --- MANAGER'S LOGIC ---
        int fb_size = FB.size();
        int required_relations = static_cast<int>(fb_size*1.3);
        vector<Relation> relations;
        relations.reserve(required_relations);
        set<vector<int>> unique_exps;
        vector<int> rcvd_exps(fb_size);
        char rcvd_k_str[2048]; // the k would be sent in terms of the string

        cout << "\nStarting parallel relation collection..." << endl;
        while (relations.size() < required_relations) {
            MPI_Status status;
            MPI_Recv(rcvd_k_str, 2048, MPI_CHAR, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
            MPI_Recv(rcvd_exps.data(), fb_size, MPI_INT, status.MPI_SOURCE, 1, MPI_COMM_WORLD, &status);

            auto [it, inserted] = unique_exps.insert(rcvd_exps);
            if (inserted) {
                Relation rel;
                mpz_set_str(rel.k, rcvd_k_str, 10);
                rel.exponents = rcvd_exps;
                relations.push_back(rel);
                cout << "Manager accepted unique relation: " << relations.size() << "/" << required_relations << endl;
            }
        }
        
        // Tell workers to stop
        int stop_signal = 1;
        for (int i = 1; i < world_size; i++) {
            MPI_Send(&stop_signal, 1, MPI_INT, i, 2, MPI_COMM_WORLD);
        }
        return relations;
    } else {
        // --- WORKER'S LOGIC ---
        gmp_randstate_t random;
        gmp_randinit_default(random);
        gmp_randseed_ui(random, time(NULL) + world_rank);

        mpz_t k, y, temp,p_minus_1;
        mpz_inits(k, y, temp, p_minus_1, NULL);
        mpz_sub_ui(p_minus_1,p,1);

        int stop_signal = 0;
        MPI_Request stop_request;
        MPI_Irecv(&stop_signal, 1, MPI_INT, 0, 2, MPI_COMM_WORLD, &stop_request);

        while (!stop_signal) {
            
            mpz_urandomm(k, random, p_minus_1);
            mpz_powm(y, g, k, p);
            vector<int> exponents = get_exponent_vector(y, FB, temp);

            if (!exponents.empty()) {
                char* k_str = mpz_get_str(NULL, 10, k);
                MPI_Send(k_str, strlen(k_str) + 1, MPI_CHAR, 0, 0, MPI_COMM_WORLD);
                MPI_Send(exponents.data(), FB.size(), MPI_INT, 0, 1, MPI_COMM_WORLD);
                free(k_str);
            }

            int flag = 0;
            MPI_Test(&stop_request, &flag, MPI_STATUS_IGNORE);
            if (flag) {
                stop_signal = 1;
            }
        }

        mpz_clears(k, y, temp,p_minus_1, NULL);
        gmp_randclear(random);
        return {}; // Workers return an empty vector
    }
}

// modular inverse helper function
bool modular_inverse(mpz_t result, const mpz_t a, const mpz_t n) {
    if (mpz_invert(result, a, n) != 0) {
        return true; // result stores the inverse
    }
    return false;
}

// AX=B, so make A and B
void create_matrix(vector<vector<mpz_t*>>& A, vector<mpz_t*>& B, const vector<Relation>& relations) {
    int n_rel = relations.size();
    if (n_rel == 0) return;

    int n_vars = relations[0].exponents.size(); // fb size
    A.resize(n_rel, vector<mpz_t*>(n_vars));
    B.resize(n_rel);

    // assign memory and initialize
    for (int i = 0; i < n_rel; i++) {
        B[i] = new mpz_t[1];
        mpz_init(*B[i]);
        for (int j = 0; j < n_vars; j++) {
            A[i][j] = new mpz_t[1];
            mpz_init(*A[i][j]);
        }
    }

    // assign values to A and B
    for (int i = 0; i < n_rel; i++) {
        mpz_set(*B[i], relations[i].k);
        for (int j = 0; j < n_vars; j++) {
            mpz_set_si(*A[i][j], relations[i].exponents[j]);
        }
    }
}

// Solves the system Ax = B (mod n) using Gaussian elimination.
vector<mpz_t*> gauss_elimination(vector<vector<mpz_t*>>& A, vector<mpz_t*>& B, const mpz_t n ,vector<int>& FB) {
    int rows = A.size();
    int cols = A[0].size();
    int pivot_row = 0;

    // --- Phase 1: Forward Elimination ---
    for (int j = 0; j < cols && pivot_row < rows; j++) {
        int i = pivot_row;
        while (i < rows && mpz_sgn(*A[i][j]) == 0) i++;

        if (i < rows) {
            swap(A[pivot_row], A[i]);
            swap(B[pivot_row], B[i]);

            mpz_t inv;
            mpz_init(inv);
            
            if (!modular_inverse(inv, *A[pivot_row][j], n)) {
                // Cannot find inverse, skip this column
                mpz_clear(inv);
                continue;
            }
            
            // Normalize the pivot row
            for (int k = j; k < cols; k++) {
                mpz_mul(*A[pivot_row][k], *A[pivot_row][k], inv);
                mpz_mod(*A[pivot_row][k], *A[pivot_row][k], n);
            }
            mpz_mul(*B[pivot_row], *B[pivot_row], inv);
            mpz_mod(*B[pivot_row], *B[pivot_row], n);

            // Eliminate other rows
            for (int l = 0; l < rows; l++) {
                if (l != pivot_row) {
                    mpz_t factor;
                    mpz_init_set(factor, *A[l][j]);
                    for (int k = j; k < cols; k++) {
                        mpz_t term;
                        mpz_init(term);
                        mpz_mul(term, factor, *A[pivot_row][k]);
                        mpz_sub(*A[l][k], *A[l][k], term);
                        mpz_mod(*A[l][k], *A[l][k], n);
                        mpz_clear(term);
                    }
                    mpz_t term;
                    mpz_init(term);
                    mpz_mul(term, factor, *B[pivot_row]);
                    mpz_sub(*B[l], *B[l], term);
                    mpz_mod(*B[l], *B[l], n);
                    mpz_clear(term);
                    mpz_clear(factor);
                }
            }
            pivot_row++;
            mpz_clear(inv);
        }
    }
    //print rank after gausian elimination to be sure
    cout << "[gauss] rank = " << pivot_row << " / " << FB.size() << endl;


    // --- Phase 2: Back Substitution ---
    vector<mpz_t*> x(cols);
    for (int i = 0; i < cols; i++) {
        x[i] = new mpz_t[1];
        mpz_init(*x[i]);
    }

    for (int i = pivot_row - 1; i >= 0; i--) {
        int pivot_var = -1;
        for (int j = 0; j < cols; j++) {
            if (mpz_sgn(*A[i][j]) != 0) {
                pivot_var = j;
                break;
            }
        }
        if (pivot_var != -1) {
            mpz_set(*x[pivot_var], *B[i]);
            for (int j = pivot_var + 1; j < cols; j++) {
                mpz_t term;
                mpz_init(term);
                mpz_mul(term, *A[i][j], *x[j]);
                mpz_sub(*x[pivot_var], *x[pivot_var], term);
                mpz_mod(*x[pivot_var], *x[pivot_var], n);
                mpz_clear(term);
            }
        }
    }
    return x;
}

// find s such that beta*g^s is smooth
BetaRelation find_beta_relation(const mpz_t beta, const mpz_t p, const mpz_t g, const vector<int>& FB) {
    BetaRelation beta_rel;
    mpz_t gamma, temp ,p_minus_1;
    mpz_inits(gamma, temp, p_minus_1, NULL);
    mpz_sub_ui(p_minus_1,p,1);

    gmp_randstate_t random;
    gmp_randinit_default(random);
    gmp_randseed_ui(random, time(NULL));

    cout << "\nSearching for a smooth relation for beta..." << endl;
    int attempts = 0;
    while (true) {
        mpz_urandomm(beta_rel.s, random, p_minus_1);

        // calculate beta*g^s mod p
        mpz_powm(gamma, g, beta_rel.s, p);
        mpz_mul(gamma, gamma, beta);
        mpz_mod(gamma, gamma, p);

        // factor and check for smoothness
        vector<int> exponents = get_exponent_vector(gamma, FB, temp);
        if (!exponents.empty()) {
            cout << "Found a smooth relation after " << attempts << " attempts." << endl;
            beta_rel.exponents = exponents;
            break;
        }
        attempts++;
    }
    mpz_clears(gamma, temp,p_minus_1, NULL);
    gmp_randclear(random);
    return beta_rel;
}

// DLP solver using the beta relation and solved logarithms
void DLP_solver(mpz_t x, const BetaRelation& beta_rel, const vector<mpz_t*>& solved_logs, const mpz_t N) {
    // sum up all the logs with the values we have
    mpz_set_ui(x, 0); // start with x=0
    // x = e1*log(p1) + e2*log(p2) + ....
    for (int i = 0; i < beta_rel.exponents.size(); i++) {
        mpz_t new_term;
        mpz_init(new_term);
        mpz_mul_si(new_term, *solved_logs[i], beta_rel.exponents[i]);
        mpz_add(x, x, new_term); // x=x+new_term
        mpz_clear(new_term);
    }
    // finally x = (sum - s) mod N
    mpz_sub(x, x, beta_rel.s);
    mpz_mod(x, x, N);
}

// compute discrete log of alpha_user with respect to g_base
void compute_log_base_change(mpz_t log_alpha, const mpz_t alpha_user, const mpz_t g_base, const mpz_t p, const vector<int>& FB, const vector<mpz_t*>& solved_logs, const mpz_t N) {
    cout << "\nComputing discrete log of chosen alpha with respect to base generator..." << endl;
    BetaRelation alpha_rel;
    mpz_t gamma, temp,p_minus_1;
    mpz_inits(gamma, temp, p_minus_1, NULL);
    mpz_sub_ui(p_minus_1,p,1);

    gmp_randstate_t random;
    gmp_randinit_default(random);
    gmp_randseed_ui(random, time(NULL));

    int attempts = 0;
    while (true) {
        mpz_urandomm(alpha_rel.s, random, p_minus_1);
        
        // calculate alpha_user * g_base^s mod p
        mpz_powm(gamma, g_base, alpha_rel.s, p);
        mpz_mul(gamma, gamma, alpha_user);
        mpz_mod(gamma, gamma, p);

        vector<int> exponents = get_exponent_vector(gamma, FB, temp);
        if (!exponents.empty()) {
            cout << "Found smooth relation for alpha after " << attempts << " attempts." << endl;
            alpha_rel.exponents = exponents;
            break;
        }
        attempts++;
    }

    // Compute log_g_base(alpha_user)
    DLP_solver(log_alpha, alpha_rel, solved_logs, N);
    
    mpz_clears(gamma, temp, p_minus_1, NULL);
    gmp_randclear(random);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_size, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    chrono::high_resolution_clock::time_point start_time;
    if (world_rank == 0) {
        start_time = chrono::high_resolution_clock::now();
    }

    mpz_t p, g_base; // g_base is the fixed generator for precomputation
    mpz_inits(p, g_base, NULL);
    vector<int> FB;

    // --- Manager (rank 0) does initial setup ---
    if (world_rank == 0) {
        if (argc != 2) {
            cerr << "Usage: mpirun -np <procs> " << argv[0] << " <number_of_bits>" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int n = stoi(argv[1]);
        
        cout << "========================================" << endl;
        cout << "INDEX CALCULUS ALGORITHM" << endl;
        cout << "========================================" << endl;
        
        random_safe_prime(p, n);

        cout << "\nThe safe prime p is: ";
        mpz_out_str(stdout, 10, p);
        cout << endl;

        vector<string> generator_strings;
        int num_generators = 10;
        cout << "\nFinding " << num_generators << " generators..." << endl;
        find_generators(p, num_generators, generator_strings);

        cout << "\n========================================" << endl;
        cout << "GENERATORS OF Z*p" << endl;
        cout << "========================================" << endl;
        for (int i = 0; i < generator_strings.size(); i++) {
            cout << "  " << (i + 1) << ": " << generator_strings[i] << endl;
        }

        // Use the first generator as the base for precomputation
        mpz_set_str(g_base, generator_strings[0].c_str(), 10);
        cout << "\nUsing generator #1 as base for precomputation." << endl;

        int B;
        if (n <= 60) B = 800;
        else if (n <= 80) B = 1500;
        else if (n <= 100) B = 3000;
        else B = 5000;
        factor_base(B, FB);
    }

    // --- Broadcast problem data ---
    int p_len, g_len, fb_size;
    if (world_rank == 0) {
        p_len = mpz_sizeinbase(p, 10) + 2;
        g_len = mpz_sizeinbase(g_base, 10) + 2;
        fb_size = FB.size();
    }
    MPI_Bcast(&p_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&g_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&fb_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    char p_str[p_len];
    char g_str[g_len];
    if (world_rank != 0) {
        FB.resize(fb_size);
    }
    if (world_rank == 0) {
        mpz_get_str(p_str, 10, p);
        mpz_get_str(g_str, 10, g_base);
    }
    MPI_Bcast(p_str, p_len, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(g_str, g_len, MPI_CHAR, 0, MPI_COMM_WORLD);
    MPI_Bcast(FB.data(), fb_size, MPI_INT, 0, MPI_COMM_WORLD);

    if (world_rank != 0) {
        mpz_set_str(p, p_str, 10);
        mpz_set_str(g_base, g_str, 10);
    }

    // --- Step 4: Parallel relation collection with base generator ---
    vector<Relation> relations = collect_relations(world_rank, world_size, p, g_base, FB);

    if (world_rank == 0) {
        cout << "\nSuccessfully collected " << relations.size() << " unique relations." << endl;

        // --- Step 5: Linear Algebra Solver ---
        cout << "\nSolving system of linear equations..." << endl;
        vector<vector<mpz_t*>> A;
        vector<mpz_t*> B;
        create_matrix(A, B, relations);

        mpz_t N;
        mpz_init(N);
        mpz_sub_ui(N, p, 1);
        mpz_divexact_ui(N, N, 2); // N = q

        vector<mpz_t*> solved_logs = gauss_elimination(A, B, N ,FB);

        if (!solved_logs.empty()) {
            cout << "Successfully solved for logarithms. Pre-computation complete." << endl;

            // --- Final Interactive Part ---
            mpz_t alpha_user, beta, log_alpha, x_base, final_x;
            mpz_inits(alpha_user, beta, log_alpha, x_base, final_x, NULL);

            cout << "\n========================================" << endl;
            cout << "READY FOR FINAL DLP COMPUTATION" << endl;
            cout << "========================================" << endl;
            cout << "Enter the chosen generator alpha from the list above: ";
            char alpha_str[4096];
            cin >> alpha_str;
            mpz_set_str(alpha_user, alpha_str, 10);

            cout << "Enter target beta: ";
            char beta_str[4096];
            cin >> beta_str;
            mpz_set_str(beta, beta_str, 10);

            // Check if alpha_user is the same as g_base
            if (mpz_cmp(alpha_user, g_base) == 0) {
                // Direct computation
                cout << "\nChosen alpha is the base generator. Computing directly..." << endl;
                BetaRelation beta_rel = find_beta_relation(beta, p, g_base, FB);
                DLP_solver(final_x, beta_rel, solved_logs, N);
            } else {
                // Need base change
                cout << "\nChosen alpha differs from base generator. Performing base change..." << endl;
                
                // First compute log_g_base(alpha_user)
                compute_log_base_change(log_alpha, alpha_user, g_base, p, FB, solved_logs, N);
                
                cout << "\nlog_g_base(alpha_user) = ";
                mpz_out_str(stdout, 10, log_alpha);
                cout << endl;

                // Verify log_alpha
                mpz_t verify_alpha;
                mpz_init(verify_alpha);
                mpz_powm(verify_alpha, g_base, log_alpha, p);
                cout << "Verification: g_base^log_alpha = ";
                mpz_out_str(stdout, 10, verify_alpha);
                cout << " (should equal alpha_user)" << endl;
                mpz_clear(verify_alpha);

                // Then compute log_g_base(beta)
                BetaRelation beta_rel = find_beta_relation(beta, p, g_base, FB);
                DLP_solver(x_base, beta_rel, solved_logs, N);
                
                cout << "log_g_base(beta) = ";
                mpz_out_str(stdout, 10, x_base);
                cout << endl;

                // Verify x_base
                mpz_t verify_beta;
                mpz_init(verify_beta);
                mpz_powm(verify_beta, g_base, x_base, p);
                cout << "Verification: g_base^log_beta = ";
                mpz_out_str(stdout, 10, verify_beta);
                cout << " (should equal beta)" << endl;
                mpz_clear(verify_beta);

                // Convert: x_alpha = log_alpha(beta) = log_g_base(beta) / log_g_base(alpha)
                // We need to solve: log_alpha * x = x_base (mod N)
                mpz_t inv_log_alpha;
                mpz_init(inv_log_alpha);
                
                // Use order p-1 instead of N=(p-1)/2 for full group
                mpz_t full_order;
                mpz_init(full_order);
                mpz_sub_ui(full_order, p, 1);
                
                if (modular_inverse(inv_log_alpha, log_alpha, full_order)) {
                    mpz_mul(final_x, x_base, inv_log_alpha);
                    mpz_mod(final_x, final_x, full_order);
                    cout << "\nComputed x (mod p-1) = ";
                    mpz_out_str(stdout, 10, final_x);
                    cout << endl;
                } else {
                    cerr << "Error: Could not find modular inverse for base change." << endl;
                    // Try with N instead
                    if (modular_inverse(inv_log_alpha, log_alpha, N)) {
                        mpz_mul(final_x, x_base, inv_log_alpha);
                        mpz_mod(final_x, final_x, N);
                    } else {
                        mpz_set(final_x, x_base);
                    }
                }
                mpz_clear(inv_log_alpha);
                mpz_clear(full_order);
            }

            // Final verification with multiple attempts
            mpz_t verification;
            mpz_init(verification);
            mpz_powm(verification, alpha_user, final_x, p);
            
            bool found = false;
            if (mpz_cmp(verification, beta) == 0) {
                found = true;
            } else {
                // Try x+N
                mpz_t temp_x;
                mpz_init(temp_x);
                mpz_add(temp_x, final_x, N);
                mpz_powm(verification, alpha_user, temp_x, p);
                if (mpz_cmp(verification, beta) == 0) {
                    mpz_set(final_x, temp_x);
                    found = true;
                } else {
                    // Try N-x
                    mpz_sub(temp_x, N, final_x);
                    mpz_powm(verification, alpha_user, temp_x, p);
                    if (mpz_cmp(verification, beta) == 0) {
                        mpz_set(final_x, temp_x);
                        found = true;
                    } else {
                        // Try 2N-x
                        mpz_mul_ui(temp_x, N, 2);
                        mpz_sub(temp_x, temp_x, final_x);
                        mpz_powm(verification, alpha_user, temp_x, p);
                        if (mpz_cmp(verification, beta) == 0) {
                            mpz_set(final_x, temp_x);
                            found = true;
                        }
                    }
                }
                mpz_clear(temp_x);
            }
            
            // Final computation of verification for display
            mpz_powm(verification, alpha_user, final_x, p);

            cout << "\n========================================" << endl;
            cout << "DISCRETE LOGARITHM RESULT" << endl;
            cout << "========================================" << endl;
            cout << "x = ";
            mpz_out_str(stdout, 10, final_x);
            cout << endl;

            cout << "\nVerification:" << endl;
            cout << "alpha^x mod p = ";
            mpz_out_str(stdout, 10, verification);
            cout << "\nbeta          = ";
            mpz_out_str(stdout, 10, beta);
            cout << "\nMatch: " << (mpz_cmp(verification, beta) == 0 ? "YES ✓" : "NO ✗") << endl;

            mpz_clears(alpha_user, beta, log_alpha, x_base, final_x, verification, NULL);
        } else {
            cerr << "Error: Failed to solve the system of equations." << endl;
        }

        auto stop_time = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::seconds>(stop_time - start_time);
        cout << "\n========================================" << endl;
        cout << "Total execution time: " << duration.count() << " seconds" << endl;
        cout << "========================================" << endl;

        // --- Clean up memory ---
        for (auto& row : A) {
            for (auto& val : row) {
                mpz_clear(*val);
                delete[] val;
            }
        }
        for (auto& val : B) {
            mpz_clear(*val);
            delete[] val;
        }
        for (auto& log : solved_logs) {
            mpz_clear(*log);
            delete[] log;
        }
        mpz_clear(N);
    }

    mpz_clears(p, g_base, NULL);
    MPI_Finalize();
    return 0;
}