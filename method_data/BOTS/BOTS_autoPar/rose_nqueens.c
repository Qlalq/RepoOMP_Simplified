#include <stdlib.h>
#include <stdio.h>
#include <memory.h>
#include <alloca.h>
#include "bots.h"
#include "app-desc.h"
#include <omp.h>
#include <omp.h> 
static int solutions[] = {(1), (0), (0), (2), (10), (4), (40), (92), (352), (724), (2680), (14200), (73712), (365596)};
#define MAX_SOLUTIONS sizeof(solutions)/sizeof(int)
#ifdef FORCE_TIED_TASKS
#endif
int total_count;

int ok(int n,char *a)
{
  int i;
  int j;
  char p;
  char q;
  
#pragma omp parallel for private (p,q,i,j) firstprivate (n)
  for (i = 0; i <= n - 1; i += 1) {
    p = a[i];
    
#pragma omp parallel for private (q,j) firstprivate (p)
    for (j = i + 1; j <= n - 1; j += 1) {
      q = a[j];
      if (q == p || q == p - (j - i) || q == p + (j - i)) 
        return 0;
    }
  }
  return 1;
}
#ifndef FORCE_TIED_TASKS

void nqueens_ser(int n,int j,char *a,int *solutions)
#else
#endif
{
#ifndef FORCE_TIED_TASKS
  int res;
#endif
  int i;
  if (n == j) {
#ifndef FORCE_TIED_TASKS
     *solutions = 1;
#else
#endif
    return ;
  }
#ifndef FORCE_TIED_TASKS
   *solutions = 0;
#endif
  for (i = 0; i <= n - 1; i += 1) {{
      a[j] = ((char )i);
      if (ok(j + 1,a)) {
#ifndef FORCE_TIED_TASKS
        nqueens_ser(n,j + 1,a,&res);
         *solutions += res;
#else
#endif
      }
    }
  }
}
#if defined(IF_CUTOFF)
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#elif defined(FINAL_CUTOFF)
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#elif defined(MANUAL_CUTOFF)
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#else
#endif
#ifndef FORCE_TIED_TASKS
#endif
#else 
#ifndef FORCE_TIED_TASKS

void nqueens(int n,int j,char *a,int *solutions,int depth)
#else
#endif
{
#ifndef FORCE_TIED_TASKS
  int *csols;
#endif
  int i;
  if (n == j) {
#ifndef FORCE_TIED_TASKS
     *solutions = 1;
#else
#endif
    return ;
  }
#ifndef FORCE_TIED_TASKS
   *solutions = 0;
  csols = ((int *)(__builtin_alloca(n * sizeof(int ))));
  memset(csols,0,n * sizeof(int ));
#endif
  for (i = 0; i <= n - 1; i += 1) {{
      char *b = (char *)(__builtin_alloca(n * sizeof(char )));
      memcpy(b,a,j * sizeof(char ));
      b[j] = ((char )i);
      if (ok(j + 1,b)) 
#ifndef FORCE_TIED_TASKS
        nqueens(n,j + 1,b,&csols[i],depth);
#else
#endif
    }
  }
#ifndef FORCE_TIED_TASKS
  for (i = 0; i <= n - 1; i += 1) {
     *solutions += csols[i];
#endif
  }
}
#endif

void find_queens(int size)
{
  total_count = 0;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Computing N-Queens algorithm (n=%d) ",size);
    }
  }
  ;
{
{
      char *a;
      a = ((char *)(__builtin_alloca(size * sizeof(char ))));
#ifndef FORCE_TIED_TASKS
      nqueens(size,0,a,&total_count,0);
#else
#endif
    }
#ifdef FORCE_TIED_TASKS
#endif
  }
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout," completed!\n");
    }
  }
  ;
}

int verify_queens(int size)
{
  if (size > sizeof(solutions) / sizeof(int )) 
    return 0;
  if (total_count == solutions[size - 1]) 
    return 1;
  return 2;
}
