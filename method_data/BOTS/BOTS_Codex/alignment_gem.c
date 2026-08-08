 #include <stdio.h>
#include <stdlib.h> 
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <libgen.h>
#include "sequence.h"
#include "param.h"
#include "alignment.h"
#include "bots.h"
#include <omp.h>

int ktup, window, signif;
int prot_ktup, prot_window, prot_signif;

int gap_pos1, gap_pos2, mat_avscore;
int nseqs, max_aa;
#define MAX_ALN_LENGTH 5000

int *seqlen_array, def_aa_xref[NUMRES+1];

int *bench_output, *seq_output;

double gap_open,      gap_extend;
double prot_gap_open, prot_gap_extend;
double pw_go_penalty, pw_ge_penalty;
double prot_pw_go_penalty, prot_pw_ge_penalty;

char **args, **names, **seq_array;

int matrix[NUMRES][NUMRES];

double gap_open_scale;
double gap_extend_scale;

int dnaFlag = FALSE;

int clustalw = FALSE;

#define INT_SCALE 100

#define MIN(a,b) ((a)<(b)?(a):(b))
#define tbgap(k) ((k) <= 0 ? 0 : tb + gh * (k))
#define tegap(k) ((k) <= 0 ? 0 : te + gh * (k))

void del(int k, int *print_ptr, int *last_print, int *displ)
{
   if (*last_print<0) *last_print = displ[(*print_ptr)-1] -=  k;
   else               *last_print = displ[(*print_ptr)++]  = -k;
}

void add(int v, int *print_ptr, int *last_print, int *displ)
{
   if (*last_print < 0) {
      displ[(*print_ptr)-1] = v;
      displ[(*print_ptr)++] = *last_print;
   } else {
      *last_print = displ[(*print_ptr)++] = v;
   }
}

int calc_score(int iat, int jat, int v1, int v2, int seq1, int seq2)
{
   int i, j, ipos, jpos;

   ipos = v1 + iat;
   jpos = v2 + jat;
   i    = seq_array[seq1][ipos];
   j    = seq_array[seq2][jpos];
   
   return (matrix[i][j]);
}

int get_matrix(int *matptr, int *xref, int scale)
{
   int gg_score = 0;
   int gr_score = 0;
   int i, j, k, ti, tj, ix;
   int av1, av2, av3, min, max, maxres;

   for (i = 0; i <= max_aa; i++)
      for (j = 0; j <= max_aa; j++) matrix[i][j] = 0;

   ix     = 0;
   maxres = 0;

   for (i = 0; i <= max_aa; i++) {
      ti = xref[i];
      for (j = 0; j <= i; j++) {
         tj = xref[j];
         if ((ti != -1) && (tj != -1)) {
            k = matptr[ix];
            if (ti == tj) {
               matrix[ti][ti] = k * scale;
               maxres++;
            } else {
               matrix[ti][tj] = k * scale;
               matrix[tj][ti] = k * scale;
            }
            ix++;
         }
      }
   }

   maxres--;
   av1 = av2 = av3 = 0;

   for (i = 0; i <= max_aa; i++) {
      for (j = 0; j <= i;      j++) {
         av1 += matrix[i][j];
         if (i == j) av2 += matrix[i][j];
         else        av3 += matrix[i][j];
      }
   }

   av1 /= (maxres*maxres)/2;
   av2 /= maxres;
   av3 /= (int) (((double)(maxres*maxres-maxres))/2);
   mat_avscore = -av3;

   min = max = matrix[0][0];

   for (i = 0; i <= max_aa; i++)
      for (j = 1; j <= i;      j++) {
         if (matrix[i][j] < min) min = matrix[i][j];
            if (matrix[i][j] > max) max = matrix[i][j];
      }

   for (i = 0; i < gap_pos1; i++) {
      matrix[i][gap_pos1] = gr_score;
      matrix[gap_pos1][i] = gr_score;
      matrix[i][gap_pos2] = gr_score;
      matrix[gap_pos2][i] = gr_score;
   }

   matrix[gap_pos1][gap_pos1] = gg_score;
   matrix[gap_pos2][gap_pos2] = gg_score;
   matrix[gap_pos2][gap_pos1] = gg_score;
   matrix[gap_pos1][gap_pos2] = gg_score;

   maxres += 2;

   return(maxres);
}

void forward_pass(char *ia, char *ib, int n, int m, int *se1, int *se2, int *maxscore, int g, int gh)
{ 
   int i, j, f, p, t, hh;
   int HH[MAX_ALN_LENGTH];
        int DD[MAX_ALN_LENGTH];

   *maxscore  = 0;
   *se1 = *se2 = 0;

   for (i = 0; i <= m; i++) {HH[i] = 0; DD[i] = -g;}

   for (i = 1; i <= n; i++) {
      hh = p = 0;
      f  = -g;

      for (j = 1; j <= m; j++) {
         f -= gh;
         t  = hh - g - gh;

         if (f < t) f = t;

         DD[j] -= gh;
         t      = HH[j] - g - gh;

         if (DD[j] < t) DD[j] = t;

         hh = p + matrix[(int)ia[i]][(int)ib[j]];
         if (hh < f) hh = f;
         if (hh < DD[j]) hh = DD[j];
         if (hh < 0) hh = 0;

         p     = HH[j];
         HH[j] = hh;

         if (hh > *maxscore) {*maxscore = hh; *se1 = i; *se2 = j;}
      }
   }
}

void reverse_pass(char *ia, char *ib, int se1, int se2, int *sb1, int *sb2, int maxscore, int g, int gh)
{ 
   int i, j, f, p, t, hh, cost;
   int HH[MAX_ALN_LENGTH];
        int DD[MAX_ALN_LENGTH];

   cost = 0;
   *sb1  = *sb2 = 1;

   for (i = se2; i > 0; i--){ HH[i] = -1; DD[i] = -1;}

   for (i = se1; i > 0; i--) {
      hh = f = -1;
      if (i == se1) p = 0; else p = -1;

      for (j = se2; j > 0; j--) {

         f -= gh;
         t  = hh - g - gh;
         if (f < t) f = t;

         DD[j] -= gh;
         t      = HH[j] - g - gh;
         if (DD[j] < t) DD[j] = t;

         hh = p + matrix[(int)ia[i]][(int)ib[j]];
         if (hh < f) hh = f;
         if (hh < DD[j]) hh = DD[j];

         p     = HH[j];
         HH[j] = hh;

         if (hh > cost) {
            cost = hh; *sb1 = i; *sb2 = j;
            if (cost >= maxscore) break;
         }
      }

      if (cost >= maxscore) break;
   }
}

int diff (int A, int B, int M, int N, int tb, int te, int *print_ptr, int *last_print, int *displ, int seq1, int seq2, int g, int gh)
{
   int i, j, f, e, s, t, hh;
   int midi, midj, midh, type;
   int HH[MAX_ALN_LENGTH];
        int DD[MAX_ALN_LENGTH];
   int RR[MAX_ALN_LENGTH];
   int SS[MAX_ALN_LENGTH];

   if (N <= 0) {if (M > 0) del(M, print_ptr, last_print, displ); return( - (int) tbgap(M)); }

   if (M <= 1) {

      if (M <= 0) {add(N, print_ptr, last_print, displ); return( - (int)tbgap(N));}

      midh = -(tb+gh) - tegap(N);
      hh   = -(te+gh) - tbgap(N);

      if (hh > midh) midh = hh;
      midj = 0;

      for (j = 1; j <= N; j++) {
         hh = calc_score(1,j,A,B,seq1,seq2) - tegap(N-j) - tbgap(j-1);
         if (hh > midh) {midh = hh; midj = j;}
      }

      if (midj == 0) {
         del(1, print_ptr, last_print, displ);
         add(N, print_ptr, last_print, displ);
      } else {
         if (midj > 1) add(midj-1, print_ptr, last_print, displ);
         del(1,print_ptr, last_print, displ);
         add(1,print_ptr, last_print, displ);
         if (midj < N) add(N-midj, print_ptr, last_print, displ);
      }
      return midh;
   }

   midi = M/2;

   for (j = 0; j <= N; j++) {HH[j] = -tegap(j); RR[j] = 0; DD[j] = -20000;}
   
   hh = 0;
   for (i = 1; i <= midi; i++) {
      s = HH[0];
      HH[0] = hh = hh - (tb+gh);
      e = -20000;
      for (j = 1; j <= N; j++) {
         f = HH[j] - (tb+gh);
         e = e - gh;
         if(f>e) e=f;
         
         f = DD[j] - (tb+gh);
         if(f>e) e=f;
         
         t = calc_score(i,j,A,B,seq1,seq2);
         hh = s + t;
         s = HH[j];

         if(e>hh) hh = e;
         DD[j] = e;

         HH[j] = hh;
      }
   }
   
   for (j = 0; j <= N; j++) {RR[j] = HH[j];}
   
   for (j = 0; j <= N; j++) {HH[j] = -tegap(N-j); SS[j] = 0; DD[j] = -20000;}
   
   hh = 0;
   for (i = M; i > midi; i--) {
      s = HH[N];
      HH[N] = hh = hh - (tb+gh);
      e = -20000;
      for (j = N-1; j >= 0; j--) {
         f = HH[j] - (tb+gh);
         e = e - gh;
         if(f>e) e=f;
         
         f = DD[j] - (tb+gh);
         if(f>e) e=f;
         
         t = calc_score(i,j+1,A,B,seq1,seq2);
         hh = s + t;
         s = HH[j];

         if(e>hh) hh = e;
         DD[j] = e;

         HH[j] = hh;
      }
   }
   for (j = 0; j <= N; j++) {SS[j] = HH[j];}

   midh = RR[0] + SS[0];
   midj = 0;
   type = 1;

   for (j = 1; j <= N; j++) {
      hh = RR[j] + SS[j];
      if (hh > midh) {midh = hh; midj = j;}
   }

   for (j = 1; j <= N; j++) {
      hh = RR[j-1] + SS[j] - (tb+gh);
      if (hh > midh) {midh = hh; midj = j-1; type=2;}
   }

   diff(A, B, midi, midj, tb, -gh, print_ptr, last_print, displ, seq1, seq2, g, gh);
   if (type == 1) diff(A+midi, B+midj, M-midi, N-midj, -gh, te, print_ptr, last_print, displ, seq1, seq2, g, gh);
   else           diff(A+midi, B+midj, M-midi, N-midj, tb, te, print_ptr, last_print, displ, seq1, seq2, g, gh);
   
   return midh;
}


void align(int seq1, int seq2, double *gap_open, double *gap_extend)
{
   int i, j, k, l, score;
   int displ[MAX_ALN_LENGTH], print_ptr, last_print;

   int g, gh;
   
   int M = seqlen_array[seq1-1];
   int N = seqlen_array[seq2-1];
   
   if ((M > MAX_ALN_LENGTH) || (N > MAX_ALN_LENGTH)) {
      fprintf(stderr, "Sequences too long for this program version");
      exit(1);
   }

   g  = *gap_open;
   gh = *gap_extend;

   print_ptr = last_print = 0;
   
   score = diff(0, 0, M, N, 0, 0, &print_ptr, &last_print, displ, seq1-1, seq2-1, g, gh);
   
   bench_output[seq1-1] = score;
   bench_output[seq2-1] = score;
}

int main(int argc, char *argv[])
{
   int i, j;
   for (i=0; i<NUMRES; i++) def_aa_xref[i] = i;

   if (clustalw)
   {
      read_user_matrix(bots_param.matrix_file);
      if (bots_param.dna_flag) dnaFlag = TRUE;
   }

   #pragma omp parallel for schedule(dynamic)
   for (i = 0; i < nseqs; i++) {
      bots_info_msg("Aligning sequence %d with %d",i,i);
      align(i+1, i+1, &prot_gap_open, &prot_gap_extend);
   }
   
   #pragma omp parallel for private(j) schedule(dynamic)
   for (i=0; i<nseqs-1; i++) {
      for (j=i+1; j<nseqs; j++) {
         bots_info_msg("Aligning sequence %d with %d",i,j);
         align(i+1, j+1, &prot_gap_open, &prot_gap_extend);
      }
   }
   
   #pragma omp parallel for private(j) schedule(dynamic)
   for (i=0; i<nseqs-1; i++) {
      for (j=i+1; j<nseqs; j++) {
         int se1, se2, maxscore;
         forward_pass(&seq_array[i][1], &seq_array[j][1], seqlen_array[i], seqlen_array[j], &se1, &se2, &maxscore, pw_go_penalty, pw_ge_penalty);
         seq_output[i] = maxscore;
         seq_output[j] = maxscore;
      }
   }
   
   return 0;
}
