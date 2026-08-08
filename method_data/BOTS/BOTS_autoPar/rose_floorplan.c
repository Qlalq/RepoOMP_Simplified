#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <alloca.h>
#include <omp.h>
#include "app-desc.h"
#include "bots.h"
#define ROWS 64
#define COLS 64
#define DMAX 64
#define max(a, b) ((a > b) ? a : b)
#define min(a, b) ((a < b) ? a : b)
#include <omp.h> 
int solution = - 1;
typedef int coor[2];
typedef char ibrd[64][64];
typedef char (*pibrd)[64];
FILE *inputFile;

struct cell 
{
  int n;
  coor *alt;
  int top;
  int bot;
  int lhs;
  int rhs;
  int left;
  int above;
  int next;
}
;
struct cell *gcells;
int MIN_AREA;
ibrd BEST_BOARD;
coor MIN_FOOTPRINT;
int N;

static int starts(int id,int shape,coor *NWS,struct cell *cells)
{
  int i;
  int n;
  int top;
  int bot;
  int lhs;
  int rhs;
  int rows;
  int cols;
  int left;
  int above;
  rows = cells[id] . alt[shape][0];
  cols = cells[id] . alt[shape][1];
  left = cells[id] . left;
  above = cells[id] . above;
  if (left >= 0 && above >= 0) {
    top = cells[above] . bot + 1;
    lhs = cells[left] . rhs + 1;
    bot = top + rows;
    rhs = lhs + cols;
    if (top <= cells[left] . bot && bot >= cells[left] . top && lhs <= cells[above] . rhs && rhs >= cells[above] . lhs) {
      n = 1;
      NWS[0][0] = top;
      NWS[0][1] = lhs;
    }
     else {
      n = 0;
    }
  }
   else if (left >= 0) {
    top = (cells[left] . top - rows + 1 > 0?cells[left] . top - rows + 1 : 0);
    bot = (cells[left] . bot < 64?cells[left] . bot : 64);
    n = bot - top + 1;
    for (i = 0; i <= n - 1; i += 1) {
      NWS[i][0] = i + top;
      NWS[i][1] = cells[left] . rhs + 1;
    }
  }
   else {
    lhs = (cells[above] . lhs - cols + 1 > 0?cells[above] . lhs - cols + 1 : 0);
    rhs = (cells[above] . rhs < 64?cells[above] . rhs : 64);
    n = rhs - lhs + 1;
    for (i = 0; i <= n - 1; i += 1) {
      NWS[i][0] = cells[above] . bot + 1;
      NWS[i][1] = i + lhs;
    }
  }
  return n;
}

static int lay_down(int id,ibrd board,struct cell *cells)
{
  int i;
  int j;
  int top;
  int bot;
  int lhs;
  int rhs;
  top = cells[id] . top;
  bot = cells[id] . bot;
  lhs = cells[id] . lhs;
  rhs = cells[id] . rhs;
  for (i = top; i <= bot; i += 1) {
    for (j = lhs; j <= rhs; j += 1) {
      if (board[i][j] == 0) 
        board[i][j] = ((char )id);
       else 
        return 0;
    }
  }
  return 1;
}
#define read_integer(file,var) \
  if ( fscanf(file, "%d", &var) == EOF ) {\
	bots_message(" Bogus input file\n");\
	exit(-1);\
  }

static void read_inputs()
{
  int i;
  int j;
  int n;
  if (fscanf(inputFile,"%d",&n) == - 1) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout," Bogus input file\n");
      }
    }
    ;
    exit(- 1);
  }
  ;
  N = n;
  gcells = ((struct cell *)(malloc((n + 1) * sizeof(struct cell ))));
  gcells[0] . n = 0;
  gcells[0] . alt = 0;
  gcells[0] . top = 0;
  gcells[0] . bot = 0;
  gcells[0] . lhs = - 1;
  gcells[0] . rhs = - 1;
  gcells[0] . left = 0;
  gcells[0] . above = 0;
  gcells[0] . next = 0;
  for (i = 1; i <= n + 1 - 1; i += 1) {
    if (fscanf(inputFile,"%d",&gcells[i] . n) == - 1) {{
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," Bogus input file\n");
        }
      }
      ;
      exit(- 1);
    }
    ;
    gcells[i] . alt = ((coor *)(malloc(gcells[i] . n * sizeof(coor ))));
    for (j = 0; j <= gcells[i] . n - 1; j += 1) {
      if (fscanf(inputFile,"%d",&gcells[i] . alt[j][0]) == - 1) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout," Bogus input file\n");
          }
        }
        ;
        exit(- 1);
      }
      ;
      if (fscanf(inputFile,"%d",&gcells[i] . alt[j][1]) == - 1) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout," Bogus input file\n");
          }
        }
        ;
        exit(- 1);
      }
      ;
    }
    if (fscanf(inputFile,"%d",&gcells[i] . left) == - 1) {{
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," Bogus input file\n");
        }
      }
      ;
      exit(- 1);
    }
    ;
    if (fscanf(inputFile,"%d",&gcells[i] . above) == - 1) {{
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," Bogus input file\n");
        }
      }
      ;
      exit(- 1);
    }
    ;
    if (fscanf(inputFile,"%d",&gcells[i] . next) == - 1) {{
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," Bogus input file\n");
        }
      }
      ;
      exit(- 1);
    }
    ;
  }
  if (!feof(inputFile)) {
    if (fscanf(inputFile,"%d",&solution) == - 1) {{
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout," Bogus input file\n");
        }
      }
      ;
      exit(- 1);
    }
    ;
  }
}

static void write_outputs()
{
  int i;
  int j;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Minimum area = %d\n\n",MIN_AREA);
    }
  }
  ;
  for (i = 0; i <= MIN_FOOTPRINT[0] - 1; i += 1) {
    for (j = 0; j <= MIN_FOOTPRINT[1] - 1; j += 1) {
      if (BEST_BOARD[i][j] == 0) {{
          if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
            fprintf(stdout," ");
          }
        }
        ;
      }
       else {
        if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
          fprintf(stdout,"%c",'A' + BEST_BOARD[i][j] - 1);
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
}
#ifdef MANUAL_CUTOFF
#endif
#if defined(IF_CUTOFF)
#elif defined(FINAL_CUTOFF)
#elif defined(MANUAL_CUTOFF)
#else

static int add_cell(int id,coor FOOTPRINT,ibrd BOARD,struct cell *CELLS)
{
  int i;
  int j;
  int nn;
  int area;
  int nnc;
  int nnl;
  ibrd board;
  coor footprint;
  coor NWS[64];
  nnc = nnl = 0;
  for (i = 0; i <= CELLS[id] . n - 1; i += 1) {
    nn = starts(id,i,NWS,CELLS);
    nnl += nn;
    for (j = 0; j <= nn - 1; j += 1) {
      
#pragma omp task firstprivate(NWS,i,j,id,nn) shared(FOOTPRINT,BOARD,CELLS,MIN_AREA,MIN_FOOTPRINT,N,BEST_BOARD,nnc,bots_verbose_mode) untied
{
        struct cell cells[N + 1];
        memcpy(cells,CELLS,sizeof(struct cell ) * (N + 1));
        cells[id] . top = NWS[j][0];
        cells[id] . bot = cells[id] . top + cells[id] . alt[i][0] - 1;
        cells[id] . lhs = NWS[j][1];
        cells[id] . rhs = cells[id] . lhs + cells[id] . alt[i][1] - 1;
        memcpy(board,BOARD,sizeof(ibrd ));
        if (!lay_down(id,board,cells)) {
          ;
          goto _end;
        }
        footprint[0] = (FOOTPRINT[0] > cells[id] . bot + 1?FOOTPRINT[0] : cells[id] . bot + 1);
        footprint[1] = (FOOTPRINT[1] > cells[id] . rhs + 1?FOOTPRINT[1] : cells[id] . rhs + 1);
        area = footprint[0] * footprint[1];
        if (cells[id] . next == 0) {
          
#pragma omp critical
{
            if (area < MIN_AREA) {
              MIN_AREA = area;
              MIN_FOOTPRINT[0] = footprint[0];
              MIN_FOOTPRINT[1] = footprint[1];
              memcpy(BEST_BOARD,board,sizeof(ibrd ));
              ;
            }
          }
        }
         else if (area < MIN_AREA) {
          int local_nnc = add_cell(cells[id] . next,footprint,board,cells);
          
#pragma omp atomic
          nnc += local_nnc;
        }
         else {
          ;
        }
        _end:
        ;
      }
    }
  }
  
#pragma omp taskwait
  return nnc + nnl;
}
#endif
ibrd board;

void floorplan_init(char *filename)
{
  int i;
  int j;
  inputFile = fopen(filename,"r");
  if (((void *)0) == inputFile) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"Couldn't open %s file for reading\n",filename);
      }
    }
    ;
    exit(1);
  }
  read_inputs();
  MIN_AREA = 64 * 64;
  
#pragma omp parallel for private (i,j)
  for (i = 0; i <= 63; i += 1) {
    
#pragma omp parallel for private (j)
    for (j = 0; j <= 63; j += 1) {
      board[i][j] = 0;
    }
  }
}

void compute_floorplan()
{
  coor footprint;
  footprint[0] = 0;
  footprint[1] = 0;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Computing floorplan ");
    }
  }
  ;
  
#pragma omp parallel
  
#pragma omp single
{
#if defined(MANUAL_CUTOFF) || defined(IF_CUTOFF) || defined(FINAL_CUTOFF)
#else
    bots_number_of_tasks = (add_cell(1,footprint,board,gcells));
#endif
  }
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout," completed!\n");
    }
  }
  ;
}

void floorplan_end()
{
  write_outputs();
}

int floorplan_verify()
{
  if (solution != - 1) 
    return MIN_AREA == solution?1 : 2;
   else 
    return 0;
}
