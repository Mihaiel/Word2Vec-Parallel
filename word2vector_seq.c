/*
 * B0: sequential skip-gram with negative sampling (SGNS).
 *
 * Input  (made by prepare.py):
 *   data/generated/vocab.txt   first line: number of words, then "word count" per line
 *   data/generated/corpus.bin  the training text as int word ids
 * Output:
 *   out/W.bin        the embedding matrix W (vocab_size x DIM floats)
 *
 * Compile: gcc -O3 -march=native -o word2vector_seq word2vector_seq.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <unistd.h>          // gethostname: the name of the machine we run on

#define DIM       100       // D: length of each word vector 
#define WINDOW     5         // m: max distance between center and context 
#define NEGATIVE   5         // K: negative samples per pair 
#define EPOCHS     5         // How many times to read through the whole text (corpus that we provide)
#define ALPHA      0.025f    // Starting learning rate 
#define TABLE_SIZE 10000000  // Size of the negative-sampling table 

int vocab_size;         // the number of distinct words that our corpus might have
                        // needed for negative sampling, because we wan't to sample based off
                        // the vocab_size by picking a random word e.g.: the 7952 -> and use ^0.75
                        // on every one of the words to make sure they all get selected evenly
                        // around 71,290 unique words
                        
long long *counts;      // counts[i] = how often word i appears 

int *tokens;            // the corpus as word ids 

long long n_tokens;     // all words, repeats included, so actual words are in our training set
                        // (prepare.py cuts words that are really rare and appear less than 5 times)
                        // so it ends a bit less than actual pure word count in the corpus
                        // around 9,3 million

float *W;               // center vectors,  vocab_size x DIM 
float *C;               // context vectors, vocab_size x DIM 

int *table;             // negative-sampling table 

// Same random number generator as word2vec.c
unsigned long long random_state = 1;

unsigned long long next_random(void) {
    random_state = random_state * 25214903917ULL + 11;
    return random_state;
}

// Used in training and pretty much decides the direction and how much the model is wrong
// ALPHA decides the overall step size, how strong to push or pull the vectors 
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void load_vocab(const char *path) {
    FILE *f = fopen(path, "r");
    char word[1000];
    int i;

    if (f == NULL) 
    { 
        printf("cannot open %s\n", path); exit(1); 
    }

    fscanf(f, "%d", &vocab_size);

    counts = malloc(vocab_size * sizeof(long long));

    for (i = 0; i < vocab_size; i++) {
        fscanf(f, "%s %lld", word, &counts[i]);
    }

    fclose(f);
}

void load_corpus(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) 
    { 
        printf("cannot open %s\n", path); exit(1); 
    }

    fseek(f, 0, SEEK_END);

    n_tokens = ftell(f) / sizeof(int);

    fseek(f, 0, SEEK_SET);

    tokens = malloc(n_tokens * sizeof(int));
    fread(tokens, sizeof(int), n_tokens, f);
    fclose(f);
}

/* Word i gets a share of the table proportional to counts[i]^0.75,
   so drawing a random slot samples negatives from P_n(w). */

void build_table(void) {
    double total = 0, cumulative = 0;
    int i, pos = 0, end;
    table = malloc(TABLE_SIZE * sizeof(int));

    for (i = 0; i < vocab_size; i++) 
    {
        total += pow(counts[i], 0.75);
    }

    for (i = 0; i < vocab_size; i++) {
        cumulative += pow(counts[i], 0.75);
        end = (int)(cumulative / total * TABLE_SIZE);
        while (pos < end && pos < TABLE_SIZE) table[pos++] = i;
    }
    while (pos < TABLE_SIZE) table[pos++] = vocab_size - 1;
}

/* One SGD step for the pair (center, context), equation (11):
     g_t  = alpha * (label_t - sigmoid(C_t . W_c))
     C_t += g_t * W_c
     W_c += sum over t of g_t * C_t     
                                  */
void train_pair(int center, int context, float alpha) {
    float *w = &W[(long long)center * DIM];
    float *c;
    float grad[DIM];
    float dot, g, label;
    int k, d, target;

    for (d = 0; d < DIM; d++) 
    {
        grad[d] = 0;
    }

    for (k = 0; k <= NEGATIVE; k++) {
        if (k == 0) 
        {
            target = context; // the real context word
            label = 1;
        } 
        else 
        {
            target = table[(next_random() >> 16) % TABLE_SIZE]; // T random negative word
            if (target == context) continue;
            label = 0;
        }

        c = &C[(long long)target * DIM];
        dot = 0;

        for (d = 0; d < DIM; d++) 
        {
            dot += w[d] * c[d];
        }

        g = alpha * (label - sigmoid(dot));

        for (d = 0; d < DIM; d++)
        {
            grad[d] += g * c[d]; // uses old C_t
        } 

        for (d = 0; d < DIM; d++) 
        {
            c[d] += g * w[d];      // W_c still old 
        }
    }
    for (d = 0; d < DIM; d++) w[d] += grad[d];
}

int main(void) {
    long long i, t, j, step = 0, total_steps;
    int epoch, b;
    float alpha;
    clock_t start;
    double seconds;
    FILE *f;
    char host[256], date[64];
    time_t now;

    // The corpus is the whole plain .txt
    load_corpus("data/generated/corpus.bin");

    // The vocabulary is build from the corpus -> e.g.: the = 0, king = 1, rules = 2 ...
    load_vocab("data/generated/vocab.txt");
    build_table();
    printf("vocab %d words, corpus %lld tokens\n", vocab_size, n_tokens);

    // These are our word vectors
    //  W: small random values, C: zeros (as the in the original paper)
    W = malloc((long long)vocab_size * DIM * sizeof(float));
    C = malloc((long long)vocab_size * DIM * sizeof(float));
    
    for (i = 0; i < (long long)vocab_size * DIM; i++) {
        W[i] = ((next_random() & 0xFFFF) / 65536.0f - 0.5f) / DIM;
        C[i] = 0;
    }

    total_steps = EPOCHS * n_tokens;
    start = clock();

    for (epoch = 0; epoch < EPOCHS; epoch++) {
        for (t = 0; t < n_tokens; t++) {

            // learning rate falls linearly to (almost) 0 
            alpha = ALPHA * (1.0f - (float)step / total_steps);
            if (alpha < ALPHA * 0.0001f) alpha = ALPHA * 0.0001f;
            step++;

            // random window size between 1 and WINDOW, as in original word2vec paper
            b = WINDOW - (int)(next_random() % WINDOW);

            for (j = t - b; j <= t + b; j++) {
                if (j < 0 || j >= n_tokens || j == t) continue;
                // center, context, alpha
                train_pair(tokens[t], tokens[j], alpha);
            }
        }
        printf("epoch %d done\n", epoch + 1);
    }

    seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("training time: %.2f s\n", seconds);
    printf("throughput:    %.3f M words/s\n", total_steps / seconds / 1e6);

    f = fopen("out/W.bin", "wb");
    fwrite(W, sizeof(float), (long long)vocab_size * DIM, f);
    fclose(f);
    printf("saved out/W.bin\n");

    // Add this run to the shared results file. Every version appends its own block,
    // so all the numbers for the report end up in one place (out/results.txt)
    gethostname(host, sizeof(host));
    now = time(NULL);
    strftime(date, sizeof(date), "%b %d %H:%M", localtime(&now));

    f = fopen("out/results.txt", "a");
    fprintf(f, "=== word2vector_seq | %s | host: %s ===\n", date, host);
    fprintf(f, "settings:   DIM=%d  WINDOW=%d  NEGATIVE=%d  EPOCHS=%d  tokens=%lld\n",
            DIM, WINDOW, NEGATIVE, EPOCHS, n_tokens);
    fprintf(f, "training:   %.2f s   (%.3f M words/s)\n", seconds, total_steps / seconds / 1e6);
    fclose(f);
    return 0;
}
