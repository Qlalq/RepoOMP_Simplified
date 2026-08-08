#include <stdio.h>
#include <stdint.h>
#include <stdlib.h> 
#include <string.h>
#include <math.h>
#include <libgen.h>
#include "bots.h"
#include "sparselu.h"
#include <omp.h> 

int checkmat(float *M,float *N)
{
  int i;
  int j;
  float r_err;
  for (i = 0; i <= bots_arg_size_1 - 1; i += 1) {
    for (j = 0; j <= bots_arg_size_1 - 1; j += 1) {
      r_err = M[i * bots_arg_size_1 + j] - N[i * bots_arg_size_1 + j];
      if (r_err == 0.0) 
        continue; 
      if (r_err < 0.0) 
        r_err = -r_err;
      if (M[i * bots_arg_size_1 + j] == 0) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout,"Checking failure: A[%d][%d]=%f  B[%d][%d]=%f; \n",i,j,M[i * bots_arg_size_1 + j],i,j,N[i * bots_arg_size_1 + j]);
          }
        }
        ;
        return 0;
      }
      r_err = r_err / M[i * bots_arg_size_1 + j];
      if (r_err > 1.0E-6) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout,"Checking failure: A[%d][%d]=%f  B[%d][%d]=%f; Relative Error=%f\n",i,j,M[i * bots_arg_size_1 + j],i,j,N[i * bots_arg_size_1 + j],r_err);
          }
        }
        ;
        return 0;
      }
    }
  }
  return 1;
}

void genmat(float *M[])
{
  int null_entry;
  int init_val;
  int i;
  int j;
  int ii;
  int jj;
  float *p;
  int a = 0;
  int b = 0;
  init_val = 1325;
  for (ii = 0; ii <= bots_arg_size - 1; ii += 1) {
    for (jj = 0; jj <= bots_arg_size - 1; jj += 1) {
      null_entry = 0;
      if (ii < jj && ii % 3 != 0) 
        null_entry = 1;
      if (ii > jj && jj % 3 != 0) 
        null_entry = 1;
      if (ii % 2 == 1) 
        null_entry = 1;
      if (jj % 2 == 1) 
        null_entry = 1;
      if (ii == jj) 
        null_entry = 0;
      if (ii == jj - 1) 
        null_entry = 0;
      if (ii - 1 == jj) 
        null_entry = 0;
      if (null_entry == 0) {
        a++;
        M[ii * bots_arg_size + jj] = ((float *)(malloc((bots_arg_size_1 * bots_arg_size_1) * sizeof(float ))));
        if (M[ii * bots_arg_size + jj] == ((void *)0)) {{
            if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
              fprintf(stdout,"Error: Out of memory\n");
            }
          }
          ;
          exit(101);
        }
        p = M[ii * bots_arg_size + jj];
        
#pragma omp parallel for private (init_val,i,j) firstprivate (bots_arg_size_1)
        for (i = 0; i <= bots_arg_size_1 - 1; i += 1) {
          for (j = 0; j <= bots_arg_size_1 - 1; j += 1) {
            init_val = 3125 * init_val % 65536;
             *p = ((float )((init_val - 32768.0) / 16384.0));
            p++;
          }
        }
      }
       else {
        b++;
        M[ii * bots_arg_size + jj] = ((void *)0);
      }
    }
  }
  ;
}

void print_structure(char *name,float *M[])
{
  int ii;
  int jj;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Structure for matrix %s @ 0x%p\n",name,M);
    }
  }
  ;
  for (ii = 0; ii <= bots_arg_size - 1; ii += 1) {
    for (jj = 0; jj <= bots_arg_size - 1; jj += 1) {
      if (M[ii * bots_arg_size + jj] != ((void *)0)) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout,"x");
          }
        }
        ;
      }
       else {
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," ");
        }
      }
      ;
    }
{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"\n");
      }
    }
    ;
  }
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"\n");
    }
  }
  ;
}

float *allocate_clean_block()
{
  int i;
  int j;
  float *p;
  float *q;
  p = ((float *)(malloc((bots_arg_size_1 * bots_arg_size_1) * sizeof(float ))));
  q = p;
  if (p != ((void *)0)) {
    
#pragma omp parallel for private (i,j) firstprivate (bots_arg_size_1)
    for (i = 0; i <= bots_arg_size_1 - 1; i += 1) {
      for (j = 0; j <= bots_arg_size_1 - 1; j += 1) {
         *p = 0.0;
        p++;
      }
    }
  }
   else {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"Error: Out of memory\n");
      }
    }
    ;
    exit(101);
  }
  return q;
}

void lu0(float *diag)
{
  int i;
  int j;
  int k;
  for (k = 0; k <= bots_arg_size_1 - 1; k += 1) {
    for (i = k + 1; i <= bots_arg_size_1 - 1; i += 1) {
      diag[i * bots_arg_size_1 + k] = diag[i * bots_arg_size_1 + k] / diag[k * bots_arg_size_1 + k];
      for (j = k + 1; j <= bots_arg_size_1 - 1; j += 1) {
        diag[i * bots_arg_size_1 + j] = diag[i * bots_arg_size_1 + j] - diag[i * bots_arg_size_1 + k] * diag[k * bots_arg_size_1 + j];
      }
    }
  }
}

void bdiv(float *diag,float *row)
{
  int i;
  int j;
  int k;
  for (i = 0; i <= bots_arg_size_1 - 1; i += 1) {
    for (k = 0; k <= bots_arg_size_1 - 1; k += 1) {
      row[i * bots_arg_size_1 + k] = row[i * bots_arg_size_1 + k] / diag[k * bots_arg_size_1 + k];
      for (j = k + 1; j <= bots_arg_size_1 - 1; j += 1) {
        row[i * bots_arg_size_1 + j] = row[i * bots_arg_size_1 + j] - row[i * bots_arg_size_1 + k] * diag[k * bots_arg_size_1 + j];
      }
    }
  }
}

void bmod(float *row,float *col,float *inner)
{
  int i;
  int j;
  int k;
  for (i = 0; i <= bots_arg_size_1 - 1; i += 1) {
    for (j = 0; j <= bots_arg_size_1 - 1; j += 1) {
      for (k = 0; k <= bots_arg_size_1 - 1; k += 1) {
        inner[i * bots_arg_size_1 + j] = inner[i * bots_arg_size_1 + j] - row[i * bots_arg_size_1 + k] * col[k * bots_arg_size_1 + j];
      }
    }
  }
}

void fwd(float *diag,float *col)
{
  int i;
  int j;
  int k;
  for (j = 0; j <= bots_arg_size_1 - 1; j += 1) {
    for (k = 0; k <= bots_arg_size_1 - 1; k += 1) {
      for (i = k + 1; i <= bots_arg_size_1 - 1; i += 1) {
        col[i * bots_arg_size_1 + j] = col[i * bots_arg_size_1 + j] - diag[i * bots_arg_size_1 + k] * col[k * bots_arg_size_1 + j];
      }
    }
  }
}

void sparselu_init(float ***pBENCH,char *pass)
{
   *pBENCH = ((float **)(malloc((bots_arg_size * bots_arg_size) * sizeof(float *))));
  genmat( *pBENCH);
  print_structure(pass, *pBENCH);
}

void sparselu_seq_call(float **BENCH)
{
  int ii;
  int jj;
  int kk;
  for (kk = 0; kk <= bots_arg_size - 1; kk += 1) {
    lu0(BENCH[kk * bots_arg_size + kk]);
    for (jj = kk + 1; jj <= bots_arg_size - 1; jj += 1) {
      if (BENCH[kk * bots_arg_size + jj] != ((void *)0)) {
        fwd(BENCH[kk * bots_arg_size + kk],BENCH[kk * bots_arg_size + jj]);
      }
    }
    for (ii = kk + 1; ii <= bots_arg_size - 1; ii += 1) {
      if (BENCH[ii * bots_arg_size + kk] != ((void *)0)) {
        bdiv(BENCH[kk * bots_arg_size + kk],BENCH[ii * bots_arg_size + kk]);
      }
    }
    for (ii = kk + 1; ii <= bots_arg_size - 1; ii += 1) {
      if (BENCH[ii * bots_arg_size + kk] != ((void *)0)) 
        for (jj = kk + 1; jj <= bots_arg_size - 1; jj += 1) {
          if (BENCH[kk * bots_arg_size + jj] != ((void *)0)) {
            if (BENCH[ii * bots_arg_size + jj] == ((void *)0)) 
              BENCH[ii * bots_arg_size + jj] = allocate_clean_block();
            bmod(BENCH[ii * bots_arg_size + kk],BENCH[kk * bots_arg_size + jj],BENCH[ii * bots_arg_size + jj]);
          }
        }
    }
  }
}

void sparselu_par_call(float **BENCH)
{
  int ii;
  int jj;
  int kk;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Computing SparseLU Factorization (%dx%d matrix with %dx%d blocks) ",bots_arg_size,bots_arg_size,bots_arg_size_1,bots_arg_size_1);
    }
  }
  ;
{
    for (kk = 0; kk <= bots_arg_size - 1; kk += 1) {
      lu0(BENCH[kk * bots_arg_size + kk]);
      for (jj = kk + 1; jj <= bots_arg_size - 1; jj += 1) {
        if (BENCH[kk * bots_arg_size + jj] != ((void *)0)) {
          fwd(BENCH[kk * bots_arg_size + kk],BENCH[kk * bots_arg_size + jj]);
        }
      }
      for (ii = kk + 1; ii <= bots_arg_size - 1; ii += 1) {
        if (BENCH[ii * bots_arg_size + kk] != ((void *)0)) {
          bdiv(BENCH[kk * bots_arg_size + kk],BENCH[ii * bots_arg_size + kk]);
        }
      }
      for (ii = kk + 1; ii <= bots_arg_size - 1; ii += 1) {
        if (BENCH[ii * bots_arg_size + kk] != ((void *)0)) 
          for (jj = kk + 1; jj <= bots_arg_size - 1; jj += 1) {
            if (BENCH[kk * bots_arg_size + jj] != ((void *)0)) {
              if (BENCH[ii * bots_arg_size + jj] == ((void *)0)) 
                BENCH[ii * bots_arg_size + jj] = allocate_clean_block();
              bmod(BENCH[ii * bots_arg_size + kk],BENCH[kk * bots_arg_size + jj],BENCH[ii * bots_arg_size + jj]);
            }
          }
      }
    }
  }
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout," completed!\n");
    }
  }
  ;
}

void sparselu_fini(float **BENCH,char *pass)
{
  print_structure(pass,BENCH);
}

int sparselu_check(float **SEQ,float **BENCH)
{
  int ii;
  int jj;
  int ok = 1;
  for (ii = 0; ii < bots_arg_size && ok; ii++) {
    for (jj = 0; jj < bots_arg_size && ok; jj++) {
      if (SEQ[ii * bots_arg_size + jj] == ((void *)0) && BENCH[ii * bots_arg_size + jj] != ((void *)0)) 
        ok = 0;
      if (SEQ[ii * bots_arg_size + jj] != ((void *)0) && BENCH[ii * bots_arg_size + jj] == ((void *)0)) 
        ok = 0;
      if (SEQ[ii * bots_arg_size + jj] != ((void *)0) && BENCH[ii * bots_arg_size + jj] != ((void *)0)) 
        ok = checkmat(SEQ[ii * bots_arg_size + jj],BENCH[ii * bots_arg_size + jj]);
    }
  }
  if (ok) 
    return 1;
   else 
    return 2;
}
