#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include "app-desc.h"
#include "bots.h"
#include "health.h"
int sim_level;
int sim_cities;
int sim_population_ratio;
int sim_time;
int sim_assess_time;
int sim_convalescence_time;
int sim_seed;
float sim_get_sick_p;
float sim_convalescence_p;
float sim_realloc_p;
int sim_pid = 0;
int res_population;
int res_hospitals;
int res_personnel;
int res_checkin;
int res_village;
int res_waiting;
int res_assess;
int res_inside;
float res_avg_stay;

float my_rand(int32_t *seed)
{
  int32_t k;
  int32_t idum =  *seed;
  idum ^= 123459876;
  k = idum / 127773;
  idum = 16807 * (idum - k * 127773) - 2836 * k;
  idum ^= 123459876;
  if (idum < 0) 
    idum += 2147483647;
   *seed = idum * 2147483647;
  return ((float )(1.0 / 2147483647)) * idum;
}

void addList(struct Patient **list,struct Patient *patient)
{
  if ( *list == ((void *)0)) {
     *list = patient;
    patient -> back = ((void *)0);
    patient -> forward = ((void *)0);
  }
   else {
    struct Patient *aux =  *list;
    while(aux -> forward != ((void *)0))
      aux = aux -> forward;
    aux -> forward = patient;
    patient -> back = aux;
    patient -> forward = ((void *)0);
  }
}

void removeList(struct Patient **list,struct Patient *patient)
{
#if 0
#else
  if (patient -> back != ((void *)0)) 
    patient -> back -> forward = patient -> forward;
   else 
     *list = patient -> forward;
  if (patient -> forward != ((void *)0)) 
    patient -> forward -> back = patient -> back;
#endif
}

void allocate_village(struct Village **capital,struct Village *back,struct Village *next,int level,int32_t vid)
{
  int i;
  int population;
  int personnel;
  struct Village *current;
  struct Village *inext;
  struct Patient *patient;
  if (level == 0) 
     *capital = ((void *)0);
   else {
    personnel = ((int )(pow(2,level)));
    population = personnel * sim_population_ratio;
     *capital = ((struct Village *)(malloc(sizeof(struct Village ))));
    ( *capital) -> back = back;
    ( *capital) -> next = next;
    ( *capital) -> level = level;
    ( *capital) -> id = vid;
    ( *capital) -> seed = vid * (127773 + sim_seed);
    ( *capital) -> population = ((void *)0);
    for (i = 0; i <= population - 1; i += 1) {
      patient = ((struct Patient *)(malloc(sizeof(struct Patient ))));
      patient -> id = sim_pid++;
      patient -> seed = ( *capital) -> seed;
      my_rand(&( *capital) -> seed);
      patient -> hosps_visited = 0;
      patient -> time = 0;
      patient -> time_left = 0;
      patient -> home_village =  *capital;
      addList(&( *capital) -> population,patient);
    }
    ( *capital) -> hosp . personnel = personnel;
    ( *capital) -> hosp . free_personnel = personnel;
    ( *capital) -> hosp . assess = ((void *)0);
    ( *capital) -> hosp . waiting = ((void *)0);
    ( *capital) -> hosp . inside = ((void *)0);
    ( *capital) -> hosp . realloc = ((void *)0);
    omp_init_lock(&( *capital) -> hosp . realloc_lock);
    inext = ((void *)0);
    for (i = sim_cities; i >= 1; i += -1) {
      allocate_village(&current, *capital,inext,level - 1,vid * ((int32_t )sim_cities) + ((int32_t )i));
      inext = current;
    }
    ( *capital) -> forward = current;
  }
}

struct Results get_results(struct Village *village)
{
  struct Village *vlist;
  struct Patient *p;
  struct Results t_res;
  struct Results p_res;
  t_res . hosps_number = 0.0;
  t_res . hosps_personnel = 0.0;
  t_res . total_patients = 0.0;
  t_res . total_in_village = 0.0;
  t_res . total_waiting = 0.0;
  t_res . total_assess = 0.0;
  t_res . total_inside = 0.0;
  t_res . total_hosps_v = 0.0;
  t_res . total_time = 0.0;
  if (village == ((void *)0)) 
    return t_res;
  vlist = village -> forward;
  while(vlist){
    p_res = get_results(vlist);
    t_res . hosps_number += p_res . hosps_number;
    t_res . hosps_personnel += p_res . hosps_personnel;
    t_res . total_patients += p_res . total_patients;
    t_res . total_in_village += p_res . total_in_village;
    t_res . total_waiting += p_res . total_waiting;
    t_res . total_assess += p_res . total_assess;
    t_res . total_inside += p_res . total_inside;
    t_res . total_hosps_v += p_res . total_hosps_v;
    t_res . total_time += p_res . total_time;
    vlist = vlist -> next;
  }
  t_res . hosps_number += 1.0;
  t_res . hosps_personnel += village -> hosp . personnel;
  p = village -> population;
  while(p != ((void *)0)){
    t_res . total_patients += 1.0;
    t_res . total_in_village += 1.0;
    t_res . total_hosps_v += ((float )(p -> hosps_visited));
    t_res . total_time += ((float )(p -> time));
    p = p -> forward;
  }
  p = village -> hosp . waiting;
  while(p != ((void *)0)){
    t_res . total_patients += 1.0;
    t_res . total_waiting += 1.0;
    t_res . total_hosps_v += ((float )(p -> hosps_visited));
    t_res . total_time += ((float )(p -> time));
    p = p -> forward;
  }
  p = village -> hosp . assess;
  while(p != ((void *)0)){
    t_res . total_patients += 1.0;
    t_res . total_assess += 1.0;
    t_res . total_hosps_v += ((float )(p -> hosps_visited));
    t_res . total_time += ((float )(p -> time));
    p = p -> forward;
  }
  p = village -> hosp . inside;
  while(p != ((void *)0)){
    t_res . total_patients += 1.0;
    t_res . total_inside += 1.0;
    t_res . total_hosps_v += ((float )(p -> hosps_visited));
    t_res . total_time += ((float )(p -> time));
    p = p -> forward;
  }
  return t_res;
}

void check_patients_inside(struct Village *village)
{
  struct Patient *list = village -> hosp . inside;
  struct Patient *p;
  while(list != ((void *)0)){
    p = list;
    list = list -> forward;
    p -> time_left--;
    if (p -> time_left == 0) {
      village -> hosp . free_personnel++;
      removeList(&village -> hosp . inside,p);
      addList(&village -> population,p);
    }
  }
}

void check_patients_assess_par(struct Village *village)
{
  struct Patient *list = village -> hosp . assess;
  float rand;
  struct Patient *p;
  while(list != ((void *)0)){
    p = list;
    list = list -> forward;
    p -> time_left--;
    if (p -> time_left == 0) {
      rand = my_rand(&p -> seed);
      if (rand < sim_convalescence_p) {
        rand = my_rand(&p -> seed);
        if (rand > sim_realloc_p || village -> level == sim_level) {
          removeList(&village -> hosp . assess,p);
          addList(&village -> hosp . inside,p);
          p -> time_left = sim_convalescence_time;
          p -> time += p -> time_left;
        }
         else {
          village -> hosp . free_personnel++;
          removeList(&village -> hosp . assess,p);
          omp_set_lock(&village -> hosp . realloc_lock);
          addList(&village -> back -> hosp . realloc,p);
          omp_unset_lock(&village -> hosp . realloc_lock);
        }
      }
       else {
        village -> hosp . free_personnel++;
        removeList(&village -> hosp . assess,p);
        addList(&village -> population,p);
      }
    }
  }
}

void check_patients_waiting(struct Village *village)
{
  struct Patient *list = village -> hosp . waiting;
  struct Patient *p;
  while(list != ((void *)0)){
    p = list;
    list = list -> forward;
    if (village -> hosp . free_personnel > 0) {
      village -> hosp . free_personnel--;
      p -> time_left = sim_assess_time;
      p -> time += p -> time_left;
      removeList(&village -> hosp . waiting,p);
      addList(&village -> hosp . assess,p);
    }
     else {
      p -> time++;
    }
  }
}

void check_patients_realloc(struct Village *village)
{
  struct Patient *p;
  struct Patient *s;
  while(village -> hosp . realloc != ((void *)0)){
    p = s = village -> hosp . realloc;
    while(p != ((void *)0)){
      if (p -> id < s -> id) 
        s = p;
      p = p -> forward;
    }
    removeList(&village -> hosp . realloc,s);
    put_in_hosp(&village -> hosp,s);
  }
}

void check_patients_population(struct Village *village)
{
  struct Patient *list = village -> population;
  struct Patient *p;
  float rand;
  while(list != ((void *)0)){
    p = list;
    list = list -> forward;
    rand = my_rand(&p -> seed);
    if (rand < sim_get_sick_p) {
      removeList(&village -> population,p);
      put_in_hosp(&village -> hosp,p);
    }
  }
}

void put_in_hosp(struct Hosp *hosp,struct Patient *patient)
{
  patient -> hosps_visited++;
  if (hosp -> free_personnel > 0) {
    hosp -> free_personnel--;
    addList(&hosp -> assess,patient);
    patient -> time_left = sim_assess_time;
    patient -> time += patient -> time_left;
  }
   else {
    addList(&hosp -> waiting,patient);
  }
}
#if defined (IF_CUTOFF)
#elif defined (MANUAL_CUTOFF)
#else

void sim_village_par(struct Village *village)
{
  struct Village *vlist;
  if (village == ((void *)0)) 
    return ;
  vlist = village -> forward;
  while(vlist){
    sim_village_par(vlist);
    vlist = vlist -> next;
  }
  check_patients_inside(village);
  check_patients_assess_par(village);
  check_patients_waiting(village);
  check_patients_realloc(village);
  check_patients_population(village);
}
#endif

void my_print(struct Village *village)
{
  struct Village *vlist;
  struct Patient *plist;
  if (village == ((void *)0)) 
    return ;
  vlist = village -> forward;
  while(vlist){
    my_print(vlist);
    vlist = vlist -> next;
  }
  plist = village -> population;
  while(plist != ((void *)0)){
    ;
    plist = plist -> forward;
  }
  ;
}

void read_input_data(char *filename)
{
  FILE *fin;
  int res;
  if ((fin = fopen(filename,"r")) == ((void *)0)) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"Could not open sequence file (%s)\n",filename);
      }
    }
    ;
    exit(- 1);
  }
  res = fscanf(fin,"%d %d %d %d %d %d %d %f %f %f %d %d %d %d %d %d %d %d %f",&sim_level,&sim_cities,&sim_population_ratio,&sim_time,&sim_assess_time,&sim_convalescence_time,&sim_seed,&sim_get_sick_p,&sim_convalescence_p,&sim_realloc_p,&res_population,&res_hospitals,&res_personnel,&res_checkin,&res_village,&res_waiting,&res_assess,&res_inside,&res_avg_stay);
  if (res == - 1) {{
      if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
        fprintf(stdout,"Bogus input file (%s)\n",filename);
      }
    }
    ;
    exit(- 1);
  }
  fclose(fin);
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"\n");
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Number of levels    = %d\n",(int )sim_level);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Cities per level    = %d\n",(int )sim_cities);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Population ratio    = %d\n",(int )sim_population_ratio);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Simulation time     = %d\n",(int )sim_time);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Assess time         = %d\n",(int )sim_assess_time);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Convalescence time  = %d\n",(int )sim_convalescence_time);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Initial seed        = %d\n",(int )sim_seed);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Get sick prob.      = %f\n",((float )sim_get_sick_p));
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Convalescence prob. = %f\n",((float )sim_convalescence_p));
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Realloc prob.       = %f\n",((float )sim_realloc_p));
    }
  }
  ;
}

int check_village(struct Village *top)
{
  struct Results result = get_results(top);
  int answer = 1;
  if (res_population != result . total_patients) 
    answer = 2;
  if (res_hospitals != result . hosps_number) 
    answer = 2;
  if (res_personnel != result . hosps_personnel) 
    answer = 2;
  if (res_checkin != result . total_hosps_v) 
    answer = 2;
  if (res_village != result . total_in_village) 
    answer = 2;
  if (res_waiting != result . total_waiting) 
    answer = 2;
  if (res_assess != result . total_assess) 
    answer = 2;
  if (res_inside != result . total_inside) 
    answer = 2;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"\n");
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Sim. Variables      = expect / result\n");
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Total population    = %6d / %6d people\n",(int )res_population,(int )result . total_patients);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Hospitals           = %6d / %6d people\n",(int )res_hospitals,(int )result . hosps_number);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Personnel           = %6d / %6d people\n",(int )res_personnel,(int )result . hosps_personnel);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Check-in's          = %6d / %6d people\n",(int )res_checkin,(int )result . total_hosps_v);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"In Villages         = %6d / %6d people\n",(int )res_village,(int )result . total_in_village);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"In Waiting List     = %6d / %6d people\n",(int )res_waiting,(int )result . total_waiting);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"In Assess           = %6d / %6d people\n",(int )res_assess,(int )result . total_assess);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Inside Hospital     = %6d / %6d people\n",(int )res_inside,(int )result . total_inside);
    }
  }
  ;
{
    if (bots_verbose_mode >= BOTS_VERBOSE_DEFAULT) {
      fprintf(stdout,"Average Stay        = %6f / %6f u/time\n",((float )res_avg_stay),(((float )result . total_time) / result . total_patients));
    }
  }
  ;
  my_print(top);
  return answer;
}

void sim_village_main_par(struct Village *top)
{
  long i;
  for (i = 0; i <= ((long )sim_time) - 1; i += 1) {
    sim_village_par(top);
  }
}
