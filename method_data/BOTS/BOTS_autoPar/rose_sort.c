#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bots.h"
#include "app-desc.h"
#include <omp.h> 
ELM *array;
ELM *tmp;
static unsigned long rand_nxt = 0;

inline static unsigned long my_rand()
{
  rand_nxt = rand_nxt * 1103515245 + 12345;
  return rand_nxt;
}

inline static void my_srand(unsigned long seed)
{
  rand_nxt = seed;
}

inline static ELM med3(ELM a,ELM b,ELM c)
{
  if (a < b) {
    if (b < c) {
      return b;
    }
     else {
      if (a < c) 
        return c;
       else 
        return a;
    }
  }
   else {
    if (b > c) {
      return b;
    }
     else {
      if (a > c) 
        return c;
       else 
        return a;
    }
  }
}

inline static ELM choose_pivot(ELM *low,ELM *high)
{
  return med3( *low, *high,low[(high - low) / 2]);
}

static ELM *seqpart(ELM *low,ELM *high)
{
  ELM pivot;
  ELM h;
  ELM l;
  ELM *curr_low = low;
  ELM *curr_high = high;
  pivot = choose_pivot(low,high);
  while(1){
    while((h =  *curr_high) > pivot)
      curr_high--;
    while((l =  *curr_low) < pivot)
      curr_low++;
    if (curr_low >= curr_high) 
      break; 
     *(curr_high--) = l;
     *(curr_low++) = h;
  }
  if (curr_high < high) 
    return curr_high;
   else 
    return curr_high - 1;
}
#define swap(a, b) \
{ \
  ELM tmp;\
  tmp = a;\
  a = b;\
  b = tmp;\
}

static void insertion_sort(ELM *low,ELM *high)
{
  ELM *p;
  ELM *q;
  ELM a;
  ELM b;
  for (q = low + 1; q <= high; q += 1) {
    a = q[0];
    for (p = q - 1; p >= low && (b = p[0]) > a; p--) 
      p[1] = b;
    p[1] = a;
  }
}

void seqquick(ELM *low,ELM *high)
{
  ELM *p;
  while(high - low >= bots_app_cutoff_value_2){
    p = seqpart(low,high);
    seqquick(low,p);
    low = p + 1;
  }
  insertion_sort(low,high);
}

void seqmerge(ELM *low1,ELM *high1,ELM *low2,ELM *high2,ELM *lowdest)
{
  ELM a1;
  ELM a2;
  if (low1 < high1 && low2 < high2) {
    a1 =  *low1;
    a2 =  *low2;
    while(1){
      if (a1 < a2) {
         *(lowdest++) = a1;
        a1 =  *(++low1);
        if (low1 >= high1) 
          break; 
      }
       else {
         *(lowdest++) = a2;
        a2 =  *(++low2);
        if (low2 >= high2) 
          break; 
      }
    }
  }
  if (low1 <= high1 && low2 <= high2) {
    a1 =  *low1;
    a2 =  *low2;
    while(1){
      if (a1 < a2) {
         *(lowdest++) = a1;
        ++low1;
        if (low1 > high1) 
          break; 
        a1 =  *low1;
      }
       else {
         *(lowdest++) = a2;
        ++low2;
        if (low2 > high2) 
          break; 
        a2 =  *low2;
      }
    }
  }
  if (low1 > high1) {
    memcpy(lowdest,low2,sizeof(ELM ) * (high2 - low2 + 1));
  }
   else {
    memcpy(lowdest,low1,sizeof(ELM ) * (high1 - low1 + 1));
  }
}
#define swap_indices(a, b) \
{ \
  ELM *tmp;\
  tmp = a;\
  a = b;\
  b = tmp;\
}

ELM *binsplit(ELM val,ELM *low,ELM *high)
{
  ELM *mid;
  while(low != high){
    mid = low + (high - low + 1 >> 1);
    if (val <=  *mid) 
      high = mid - 1;
     else 
      low = mid;
  }
  if ( *low > val) 
    return low - 1;
   else 
    return low;
}

void cilkmerge_par(ELM *low1,ELM *high1,ELM *low2,ELM *high2,ELM *lowdest)
{
  ELM *split1;
  ELM *split2;
  long lowsize;
  if (high2 - low2 > high1 - low1) {{
      ELM *tmp;
      tmp = low1;
      low1 = low2;
      low2 = tmp;
    }
    ;
{
      ELM *tmp;
      tmp = high1;
      high1 = high2;
      high2 = tmp;
    }
    ;
  }
  if (high2 < low2) {
    memcpy(lowdest,low1,sizeof(ELM ) * (high1 - low1));
    return ;
  }
  if (high2 - low2 < bots_app_cutoff_value) {
    seqmerge(low1,high1,low2,high2,lowdest);
    return ;
  }
  split1 = (high1 - low1 + 1) / 2 + low1;
  split2 = binsplit( *split1,low2,high2);
  lowsize = split1 - low1 + split2 - low2;
   *(lowdest + lowsize + 1) =  *split1;
  cilkmerge_par(low1,split1 - 1,low2,split2,lowdest);
  cilkmerge_par(split1 + 1,high1,split2 + 1,high2,lowdest + lowsize + 2);
  return ;
}

void cilksort_par(ELM *low,ELM *tmp,long size)
{
  long quarter = size / 4;
  ELM *A;
  ELM *B;
  ELM *C;
  ELM *D;
  ELM *tmpA;
  ELM *tmpB;
  ELM *tmpC;
  ELM *tmpD;
  if (size < bots_app_cutoff_value_1) {
    seqquick(low,low + size - 1);
    return ;
  }
  A = low;
  tmpA = tmp;
  B = A + quarter;
  tmpB = tmpA + quarter;
  C = B + quarter;
  tmpC = tmpB + quarter;
  D = C + quarter;
  tmpD = tmpC + quarter;
  cilksort_par(A,tmpA,quarter);
  cilksort_par(B,tmpB,quarter);
  cilksort_par(C,tmpC,quarter);
  cilksort_par(D,tmpD,size - 3 * quarter);
  cilkmerge_par(A,A + quarter - 1,B,B + quarter - 1,tmpA);
  cilkmerge_par(C,C + quarter - 1,D,low + size - 1,tmpC);
  cilkmerge_par(tmpA,tmpC - 1,tmpC,tmpA + size - 1,A);
}

void scramble_array(ELM *array)
{
  unsigned long i;
  unsigned long j;
  for (i = 0; i <= ((unsigned long )bots_arg_size) - 1; i += 1) {
    j = my_rand();
    j = j % bots_arg_size;
{
      ELM tmp;
      tmp = array[i];
      array[i] = array[j];
      array[j] = tmp;
    }
    ;
  }
}

void fill_array(ELM *array)
{
  unsigned long i;
  my_srand(1);
  
#pragma omp parallel for private (i) firstprivate (bots_arg_size)
  for (i = 0; i <= ((unsigned long )bots_arg_size) - 1; i += 1) {
    array[i] = i;
  }
}

void sort_init()
{
  if (bots_arg_size < 4) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be less than 4, using 4 as a parameter.\n","Array size");
      }
    }
    ;
    bots_arg_size = 4;
  }
  if (bots_app_cutoff_value < 2) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be less than 2, using 2 as a parameter.\n","Sequential Merge cutoff value");
      }
    }
    ;
    bots_app_cutoff_value = 2;
  }
   else if (bots_app_cutoff_value > bots_arg_size) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be greather than vector size, using %d as a parameter.\n","Sequential Merge cutoff value",bots_arg_size);
      }
    }
    ;
    bots_app_cutoff_value = bots_arg_size;
  }
  if (bots_app_cutoff_value_1 > bots_arg_size) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be greather than vector size, using %d as a parameter.\n","Sequential Quicksort cutoff value",bots_arg_size);
      }
    }
    ;
    bots_app_cutoff_value_1 = bots_arg_size;
  }
  if (bots_app_cutoff_value_2 > bots_arg_size) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be greather than vector size, using %d as a parameter.\n","Sequential Insertion cutoff value",bots_arg_size);
      }
    }
    ;
    bots_app_cutoff_value_2 = bots_arg_size;
  }
  if (bots_app_cutoff_value_2 > bots_app_cutoff_value_1) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"%s can not be greather than %s, using %d as a parameter.\n","Sequential Insertion cutoff value","Sequential Quicksort cutoff value",bots_app_cutoff_value_1);
      }
    }
    ;
    bots_app_cutoff_value_2 = bots_app_cutoff_value_1;
  }
  array = ((ELM *)(malloc(bots_arg_size * sizeof(ELM ))));
  tmp = ((ELM *)(malloc(bots_arg_size * sizeof(ELM ))));
  fill_array(array);
  scramble_array(array);
}

void sort_par()
{
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Computing multisort algorithm (n=%d) ",bots_arg_size);
    }
  }
  ;
  cilksort_par(array,tmp,bots_arg_size);
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout," completed!\n");
    }
  }
  ;
}

int sort_verify()
{
  int i;
  int success = 1;
  
#pragma omp parallel for private (i) firstprivate (bots_arg_size)
  for (i = 0; i <= bots_arg_size - 1; i += 1) {
    if (array[i] != i) 
      success = 0;
  }
  return success?1 : 2;
}
