#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <string.h>
#include <stdbool.h>

// graph structure into CSR format
typedef struct {
    long int n; // number of vertices
    long int *row_ptr; // container of offsets
    long int *col_ind; // containers of the adjacency lists
} Graph;

// edge structure
typedef struct {
    long int u; // source vertex
    long int v; // arrival vertex
} Edge;

// function that compares edges for ordering them first considering u and then v
int compare_edges(const void *a, const void *b) {
    const Edge *x = (const Edge *)a;
    const Edge *y = (const Edge *)b;

    if (x->u < y->u)
        return -1;

    if (x->u > y->u)
        return 1;
    
    if(x->v < y->v)
	return -1;

    if(x->v > y->v)
	return 1;

    return 0;
}

//function for reading the graph
Graph* read_graph(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (f == NULL) {
        perror("Error opening file");
        return NULL;
    }

    // read the number of vertixex and the number of iterations + needed checks (there have to be nodes and edges
    long int n, m;
    if (fscanf(f, "%ld %ld", &n, &m) != 2 || n < 0 || m < 0) {
        fclose(f);
        return NULL;
    }
    if (n == 0 || m == 0) {
        fprintf(stderr, "no valid connections or vertices.\n");
        fclose(f);
        return NULL;
    }
    
    // creation of the graph + little check on the creation
    Graph* g = malloc(sizeof(Graph));
    if (g == NULL) {
        fclose(f);
        return NULL;
    }
    g->n=n;
    
    // create a temporary collection of edges
    Edge* ed = malloc(m * sizeof(Edge));
    if(ed==NULL){
	free(g);
	fclose(f);
	return NULL;
    }
    
    // reading of all the edges
    long int index=0;
    for(long int i=0; i<m; ++i){
	long int u, v;
	
	if(fscanf(f, "%ld %ld", &u, &v) != 2) {
	    free(ed);
            free(g);
            fclose(f);
            return NULL;
	}
	
	// if edges ids are not valid check
	if(u<0 || v<0 || u>=n || v>=n){
	   free(ed);
	   free(g);
	   fclose(f);
	   perror("Invalid graph");
	   return NULL;
	}

        // if there are selfloops values are not memorized
	if(u==v) continue;
        
        // if the id of u is greater than the one of v nodes are swapped to maintain the preimposed order over the graph
	if(u>v){
	    long int temp=u;
	    u=v;
	    v=temp;
	}
        
        // add the edge to the valid ones array and increase the number of saved nodes
	ed[index].u=u; 
	ed[index].v=v; 
	index++;
    }
    fclose(f);
    
    if (index == 0) {
        g->row_ptr = calloc(n + 1, sizeof(long int));
        g->col_ind = NULL;

        free(ed);

        if (g->row_ptr == NULL) {
            free(g);
            return NULL;
        }

        return g;
    }
    
    // sorting of the array
    qsort(ed, index, sizeof(Edge), compare_edges);

    // creation of the CSR
    g->row_ptr = calloc((n + 1), sizeof(long int)); // so i have the first elem already set to 0
    if (g->row_ptr == NULL) {
	free(ed);
        free(g);
        return NULL;
    }

    g->col_ind = malloc(index * sizeof(long int));
	
    if (g->col_ind == NULL){
        free(ed);
        free(g->row_ptr);
        free(g);
        return NULL;
    }

    long int v_prec=ed[0].u;
    long int degree=0;
    for(long int i=0; i<index; ++i){
	if(ed[i].u > v_prec){
	   // complete the empty cells of row_ptr until the one representing the end of the new node
	   for(long int k = v_prec + 1; k <=ed[i].u; ++k){
	  	g->row_ptr[k] = degree;
	   }
	   
	   v_prec=ed[i].u;
	}
	
	// skip double elements
	if(i>0 && ed[i].u == ed[i-1].u && ed[i].v == ed[i-1].v){
		continue;
	}
        
        // insert the v value into the col_ind container
        g->col_ind[degree++]=ed[i].v;
    }

    // Completamento row_ptr
    for (long int k = v_prec + 1; k <= n; ++k) {
        g->row_ptr[k] = degree;
    }

    /* DEBUG: if you want to see this print uncomment it
    for(int i=0;i<index;++i){
	printf("%d %d\n", ed[i].u, ed[i].v);
    }*/
    
    free(ed);
    return g;
}

// --- SEQUENTIAL MERGE ---
long int count_triangles_seq_merge(const Graph* g){
    long int tr=0; // counter variable

    // outer nodes
    for(long int i=0; i<g->n; ++i){
	long int start=g->row_ptr[i];
	long int end=g->row_ptr[i+1];
        
        // nodes which belong to the adjacency list
	for(long int p=start; p<end; ++p){	
	   long int j=g->col_ind[p];

	   long int adj_start=g->row_ptr[j];
           long int adj_end=g->row_ptr[j+1];

	   long int x=p+1;
           
           // perform the merge intersection algorithm over the two adjacency lists
	   while(x<end && adj_start<adj_end){
		if(g->col_ind[x] < g->col_ind[adj_start]){
		   x++;
		} else if(g->col_ind[x] > g->col_ind[adj_start]){
		   adj_start++;
		} else {
		   tr++;
		   x++;
		   adj_start++;
		}
	   } 
	}
    }

    return tr;
}

// --- PARALLEL IMPLEMENTATION ---
long int count_triangles_par_merge(const Graph* g){
    long int tr=0; // counter variable
    
    // this directive tells the compiler to use the scheduling policy defined as external variable and to perform a reduction over tr variable
    #pragma omp parallel for schedule(runtime) reduction(+:tr) 
    for(long int i=0; i<g->n; ++i){
	long int start=g->row_ptr[i];
	long int end=g->row_ptr[i+1];
      
	for(long int p=start; p<end; ++p){	
	   long int j=g->col_ind[p];

	   long int adj_start=g->row_ptr[j];
           long int adj_end=g->row_ptr[j+1];

	   long int x=p+1;

	   while(x<end && adj_start<adj_end){
		if(g->col_ind[x] < g->col_ind[adj_start]){
		   x++;
		} else if(g->col_ind[x] > g->col_ind[adj_start]){
		   adj_start++;
		} else {
		   tr++;
		   x++;
		   adj_start++;
		}
	   } 
	}
    }

    return tr;

}

// --- BINARY SEARCH ---
long int count_triangles_seq_bin(const Graph* g){
   long int tr=0; // counter variable

   // outer nodes
   for(long int i=0; i<g->n; ++i){
	long int start=g->row_ptr[i];
	long int end=g->row_ptr[i+1];
        
        // nodes which belong to the adjacency list
	for(long int p=start; p<end; ++p){	
	   long int j=g->col_ind[p];
	   
	   long int sp=g->row_ptr[j];
	   long int ep=g->row_ptr[j+1];
	   
	   // apply the binary search looking for the elements of the shorter list into the longer one
	   // this if check wether the longest list is the one of the arrival node or the remain one of the outer node
	   if(end-(p+1) < ep-sp){
	    for(long int c=p+1; c<end; ++c){
		     long int s=sp;
		     long int e=ep;
		     long int jj=g->col_ind[c];
		     while(s<e){
			  long int m=(s+e)/2;
			  if(g->col_ind[m]<jj){
			     s=m+1;
			  } else if(g->col_ind[m]>jj){
			     e=m;
			  } else {
			     tr++;
			     break;
			  } 
	            }	    
	      }
	   } else {
	     for(long int c=sp; c<ep; ++c){
		     long int s=p+1;
		     long int e=end;
		     long int jj=g->col_ind[c];
		     while(s<e){
			  long int m=(s+e)/2;
			  if(g->col_ind[m]<jj){
			     s=m+1;
			  } else if(g->col_ind[m]>jj){
			     e=m;
			  } else {
			     tr++;
			     break;
			  } 
	         	   }	    
	      }
	    }
	}
    }

    return tr;
}

// --- PARALLEL IMPLEMENTATION ---
long int count_triangles_par_bin(const Graph* g){
   long int tr=0;
   
   // this directive tells the compiler to use the scheduling policy defined as external variable and to perform a reduction over tr variable
   #pragma omp parallel for schedule(runtime) reduction(+:tr)
   for(long int i=0; i<g->n; ++i){
	long int start=g->row_ptr[i];
	long int end=g->row_ptr[i+1];

	for(long int p=start; p<end; ++p){	
	   long int j=g->col_ind[p];
	   
	   long int sp=g->row_ptr[j];
	   long int ep=g->row_ptr[j+1];
	   
	   if(end-(p+1) < ep-sp){
	    for(long int c=p+1; c<end; ++c){
		     long int s=sp;
		     long int e=ep;
		     long int jj=g->col_ind[c];
		     while(s<e){
			  long int m=(s+e)/2;
			  if(g->col_ind[m]<jj){
			     s=m+1;
			  } else if(g->col_ind[m]>jj){
			     e=m;
			  } else {
			     tr++;
			     break;
			  } 
	            }	    
	      }
	   } else {
	     for(long int c=sp; c<ep; ++c){
		     long int s=p+1;
		     long int e=end;
		     long int jj=g->col_ind[c];
		     while(s<e){
			  long int m=(s+e)/2;
			  if(g->col_ind[m]<jj){
			     s=m+1;
			  } else if(g->col_ind[m]>jj){
			     e=m;
			  } else {
			     tr++;
			     break;
			  } 
	           }	    
	      }
	    }
	}
    }

    return tr;
}

// Function that puts the execution times in order to allow to extract the median
int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    if (x < y) return -1;
    if (x > y) return 1;
    return 0;
}

// Computes the median
double get_median(double *arr, int n) {
    if (n % 2 == 0)
        return (arr[n / 2 - 1] + arr[n / 2]) / 2.0;
    return arr[n / 2];
}

// Compute the 90° percetile
double get_p90(double *arr, int n) {
    int idx = (9 * n + 9) / 10 - 1; // nearest rank
    return arr[idx];
}




int main(int argc, char *argv[]) {
    // check if there are all the parameters
    if (argc != 3) {
        printf("Usage: %s <graph_file> <schedule>\n", argv[0]);
        return 1;
    }

    Graph *g = read_graph(argv[1]);
    int num_runs = 10;
    int warm_up_runs = 3;
    int num_threads = omp_get_max_threads(); // read the value of OMP_NUM_THREADS

    // check if the graph was created correctly
    if (g == NULL) {
        printf("Error reading graph\n");
        return 1;
    }
    
    // Array for saving the execution times
    double *t_seq_merge = malloc(num_runs * sizeof(double));
    if(t_seq_merge==NULL){
        printf("Error\n");
        free(g->row_ptr);
        free(g->col_ind);
        free(g);
        return 1;
    }
    
    double *t_seq_bin   = malloc(num_runs * sizeof(double));
    if(t_seq_bin==NULL){
        printf("Error\n");
        free(t_seq_merge);
        free(g->row_ptr);
        free(g->col_ind);
        free(g);
        return 1;
    }
    
    double *t_par_merge = malloc(num_runs * sizeof(double));
    if(t_par_merge==NULL){
        printf("Error\n");
        free(t_seq_merge);
        free(t_seq_bin);
        free(g->row_ptr);
        free(g->col_ind);
        free(g);
        return 1;
    }
    
    double *t_par_bin   = malloc(num_runs * sizeof(double));
    if(t_par_bin==NULL){
        printf("Error\n");
        free(t_seq_merge);
        free(t_seq_bin);
        free(t_par_merge);
        free(g->row_ptr);
        free(g->col_ind);
        free(g);
        return 1;
    }
    
    // Results of the triangle counting algorithms
    long int ts1, ts2, tp1, tp2;

    printf("Dataset: %s | V = %ld | E (CSR) = %ld | Threads = %d\n", argv[1], g->n, g->row_ptr[g->n], num_threads);
    
   // debug if adiacency lists and CSR format wanted to be seen
   /* printf("\nrow_ptr:\n");
    for (long int i = 0; i <= g->n; i++) {
        printf("%ld ", g->row_ptr[i]);
    }

    printf("\n\ncol_ind:\n");
    for (long int i = 0; i < g->row_ptr[g->n]; i++) {
        printf("%ld ", g->col_ind[i]);
    }

    printf("\n\nAdjacency lists (u < v):\n");

    for (long int u = 0; u < g->n; u++) {

        printf("%ld: ", u);

        for (long int j = g->row_ptr[u];
             j < g->row_ptr[u + 1]; j++) {

            printf("%ld ", g->col_ind[j]);
        }

        printf("\n");
    }*/
    
    // Warm up session
    for(int i=0; i<warm_up_runs; ++i){
      ts1 = count_triangles_seq_merge(g);
      ts2 = count_triangles_seq_bin(g);
      tp1 = count_triangles_par_merge(g);
      tp2 = count_triangles_par_bin(g);
    }

    /* Repeated benchmark */
    for (int rep = 0; rep < num_runs; ++rep) {
        double t = omp_get_wtime();
        ts1=count_triangles_seq_merge(g);
        t_seq_merge[rep] = omp_get_wtime() - t;
        
        t = omp_get_wtime();
        ts2=count_triangles_seq_bin(g);
        t_seq_bin[rep] = omp_get_wtime() - t;

        t = omp_get_wtime();
        tp1=count_triangles_par_merge(g);
        t_par_merge[rep] = omp_get_wtime() - t;
        
        t = omp_get_wtime();
        tp2=count_triangles_par_bin(g);
        t_par_bin[rep] = omp_get_wtime() - t;
    }

    /* compare the parallel result with the serial one */
    bool errors = !(ts1==ts2 && ts2==tp1 && tp1==tp2);

    if(errors){
      printf("\nERROR: CONFLICT COUNTS!\n\n---Sequential algorithm with merge---\n");
      printf( "n triangles: %ld\n ", ts1);

      printf("\n\n---Sequential algorithm with binary search---\n");
      printf( "n triangles: %ld\n ", ts2);
      
      printf("\n\n---Parallel algorithm with merge---\n\n");
      printf( "n triangles: %ld\n ", tp1);

      printf("\n\n---Parallel algorithm with binary search---\n");
      printf( "n triangles: %ld\n ", tp2);
    } else {
      printf("\nCOHERENT RESULTS: tot triangles = %ld", ts1);
      
      //saving results in a csv file  
      FILE *csv = fopen("../results/raw_timings.csv", "a");
      if (csv != NULL) {
        for (int rep = 0; rep < num_runs; ++rep) {
          fprintf(csv, "%s,%d,%s,seq_merge,%d,%.9f\n", argv[1], num_threads, argv[2], rep, t_seq_merge[rep]);
          fprintf(csv, "%s,%d,%s,seq_bin,%d,%.9f\n",   argv[1], num_threads, argv[2],  rep, t_seq_bin[rep]);
          fprintf(csv, "%s,%d,%s,par_merge,%d,%.9f\n", argv[1], num_threads, argv[2], rep, t_par_merge[rep]);
          fprintf(csv, "%s,%d,%s,par_bin,%d,%.9f\n",   argv[1], num_threads, argv[2], rep, t_par_bin[rep]);
        }
        fclose(csv);
      }
      
      // Reorder the times to compute the median and the percentile
      qsort(t_seq_merge, num_runs, sizeof(double), compare_doubles);
      qsort(t_seq_bin,   num_runs, sizeof(double), compare_doubles);
      qsort(t_par_merge, num_runs, sizeof(double), compare_doubles);
      qsort(t_par_bin,   num_runs, sizeof(double), compare_doubles);
      
      double med_sm = get_median(t_seq_merge, num_runs);
      double med_sb = get_median(t_seq_bin,   num_runs);
      double med_pm = get_median(t_par_merge, num_runs);
      double med_pb = get_median(t_par_bin,   num_runs);
      
      double per_sm = get_p90(t_seq_merge, num_runs);
      double per_sb = get_p90(t_seq_bin,   num_runs);
      double per_pm = get_p90(t_par_merge, num_runs);
      double per_pb = get_p90(t_par_bin,   num_runs);
      
      printf("\n\n --- STATISTICS (Median and 90°percentile) ---\n\n");
      printf("Seq Merge   : %.5f s | p90: %.5f s\n", med_sm, per_sm);
      printf("Seq Bin     : %.5f s | p90: %.5f s\n", med_sb, per_sb);
      printf("Par Merge   : %.5f s | p90: %.5f s | Speedup (vs SeqMerge): %.2fx\n", med_pm, per_pm, med_sm / med_pm);
      printf("Par Bin     : %.5f s | p90: %.5f s | Speedup (vs SeqBin)  : %.2fx\n", med_pb, per_pb, med_sb / med_pb);
    }
    
    // manage the heap memory deallocation
    free(t_seq_merge);
    free(t_seq_bin);
    free(t_par_merge);
    free(t_par_bin);
    free(g->row_ptr);
    free(g->col_ind);
    free(g);

    return 0;
}
