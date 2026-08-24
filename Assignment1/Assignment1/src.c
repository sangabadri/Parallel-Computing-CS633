#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Message tags for different communication phases
#define TAG_D1 10  // communication with D1-distance partner
#define TAG_D2 20  // communication with D2-distance partner
#define TAG_FINAL 99 // final reduction communication to rank 0

int main(int argc, char *argv[])
{
  // -------------------------------------------------------------------
  // Input argument parsing
  // Expected run format:
  // mpirun -np P ./assign_1 M D1 D2 T seed
  // -------------------------------------------------------------------

  if (argc != 6)
  {
    printf("Format: mpirun -np P ./assign_1 M D1 D2 T seed\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  int M = atoi(argv[1]);
  int D1 = atoi(argv[2]);
  int D2 = atoi(argv[3]);
  int T = atoi(argv[4]);
  int seed = atoi(argv[5]);

  int rank, P;
  double start_time, end_time, elapsed_time;

  // -------------------------------------------------------------------
  // MPI initialization and rank discovery
  // -------------------------------------------------------------------

  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &P);

  srand(seed);  // initialize random generator (same seed for all ranks)

  // -------------------------------------------------------------------
  // Memory allocation for communication buffers
  // -------------------------------------------------------------------

  double *data_received = (double *)malloc(M * sizeof(double));
  double *data_at_D1 = (double *)malloc(M * sizeof(double));
  double *data_at_D2 = (double *)malloc(M * sizeof(double));
  double *buffer_updated_for_D1 = (double *)malloc(M * sizeof(double));
  double *buffer_updated_for_D2 = (double *)malloc(M * sizeof(double));

  if (rank <= P - 1 - D1)
  {
    for (int i = 0; i < M; i++)
    {
      data_received[i] = (double)rand() * (rank + 1) / 10000.0;
    }
  }
  
  // Start timing AFTER initialization
  start_time = MPI_Wtime();

  // -------------------------------------------------------------------
  // Main iterative communication-computation loop (T iterations)
  // -------------------------------------------------------------------

  for (int it = 0; it < T; it++)
  {
    // ================================================================
    // D1 COMMUNICATION PHASE (Two-phase send/receive ordering)
    // ================================================================

    // ---- D1 Sender Phase A ----
    if (rank <= P - 1 - D1 && (rank / D1) % 2 == 0)
    {
      if (it > 0)
      {
        for (int i = 0; i < M; i++)
          data_received[i] = buffer_updated_for_D1[i];
      }
      MPI_Send(data_received, M, MPI_DOUBLE, rank + D1, TAG_D1, MPI_COMM_WORLD);
      MPI_Recv(data_at_D1, M, MPI_DOUBLE, rank + D1, TAG_D1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // ---- D1 Receiver Phase A ----
    if (rank >= D1 && (rank / D1) % 2 == 1)
    {
      MPI_Recv(data_received, M, MPI_DOUBLE, rank - D1, TAG_D1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

      // Computation at D1 receiver: square operation
      for (int i = 0; i < M; i++)
      {
        data_at_D1[i] = data_received[i] * data_received[i];
      }
      MPI_Send(data_at_D1, M, MPI_DOUBLE, rank - D1, TAG_D1, MPI_COMM_WORLD);
    }

    // ---- D1 Sender Phase B ----
    if (rank <= P - 1 - D1 && (rank / D1) % 2 == 1)
    {
      if (it > 0)
      {
        for (int i = 0; i < M; i++)
          data_received[i] = buffer_updated_for_D1[i];
      }
      MPI_Send(data_received, M, MPI_DOUBLE, rank + D1, TAG_D1, MPI_COMM_WORLD);
      MPI_Recv(data_at_D1, M, MPI_DOUBLE, rank + D1, TAG_D1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // ---- D1 Receiver Phase B ----
    if (rank >= D1 && (rank / D1) % 2 == 0)
    {
      MPI_Recv(data_received, M, MPI_DOUBLE, rank - D1, TAG_D1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      for (int i = 0; i < M; i++)
      {
        data_at_D1[i] = data_received[i] * data_received[i];
      }
      MPI_Send(data_at_D1, M, MPI_DOUBLE, rank - D1, TAG_D1, MPI_COMM_WORLD);
    }

    // ================================================================
    // D2 COMMUNICATION PHASE (same structure as D1)
    // ================================================================

    // ---- D2 Sender Phase A ----
    if (rank <= P - 1 - D2 && (rank / D2) % 2 == 0)
    {
      if (it > 0)
      {
        for (int i = 0; i < M; i++)
          data_received[i] = buffer_updated_for_D2[i];
      }
      MPI_Send(data_received, M, MPI_DOUBLE, rank + D2, TAG_D2, MPI_COMM_WORLD);
      MPI_Recv(data_at_D2, M, MPI_DOUBLE, rank + D2, TAG_D2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // ================================================================
    // D2 COMMUNICATION PHASE (same structure as D1)
    // ================================================================

    // ---- D2 Receiver Phase A ----
    if (rank >= D2 && (rank / D2) % 2 == 1)
    {
      MPI_Recv(data_received, M, MPI_DOUBLE, rank - D2, TAG_D2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      // Computation at D2 receiver: logarithm
      for (int i = 0; i < M; i++)
      {
        data_at_D2[i] = log(data_received[i]);
      }
      MPI_Send(data_at_D2, M, MPI_DOUBLE, rank - D2, TAG_D2, MPI_COMM_WORLD);
    }

    // ---- D2 Sender Phase B ----
    if (rank <= P - 1 - D2 && (rank / D2) % 2 == 1)
    {
      if (it > 0)
      {
        for (int i = 0; i < M; i++)
          data_received[i] = buffer_updated_for_D2[i];
      }
      MPI_Send(data_received, M, MPI_DOUBLE, rank + D2, TAG_D2, MPI_COMM_WORLD);
      MPI_Recv(data_at_D2, M, MPI_DOUBLE, rank + D2, TAG_D2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // ---- D2 Receiver Phase B ----
    if (rank >= D2 && (rank / D2) % 2 == 0)
    {
      MPI_Recv(data_received, M, MPI_DOUBLE, rank - D2, TAG_D2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      for (int i = 0; i < M; i++)
      {
        data_at_D2[i] = log(data_received[i]);
      }
      MPI_Send(data_at_D2, M, MPI_DOUBLE, rank - D2, TAG_D2, MPI_COMM_WORLD);
    }

    // ================================================================
    // Update buffers for next iteration (sender-side computation)
    // ================================================================
    if (rank <= P - 1 - D1)
    {
      for (int i = 0; i < M; i++)
      {
        buffer_updated_for_D1[i] = (unsigned long long)data_at_D1[i] % 100000;
      }
    }
    if (rank <= P - 1 - D2)
    {
      for (int i = 0; i < M; i++)
      {
        buffer_updated_for_D2[i] = data_at_D2[i] * 100000;
      }
    }
  }

  // -------------------------------------------------------------------
  // Final reduction: send local maxima to rank 0
  // -------------------------------------------------------------------
  if (rank <= P - 1 - D1)
  {
    double max_D1 = -INFINITY, max_D2 = -INFINITY;
    for (int i = 0; i < M; i++)
    {
      if (data_at_D1[i] > max_D1)
        max_D1 = data_at_D1[i];
      if (rank <= P - 1 - D2){
        if (data_at_D2[i] > max_D2)
          max_D2 = data_at_D2[i];
      }
    }
    MPI_Send(&max_D1, 1, MPI_DOUBLE, 0, TAG_FINAL, MPI_COMM_WORLD);
    if (rank <= P - 1 - D2){
      MPI_Send(&max_D2, 1, MPI_DOUBLE, 0, TAG_FINAL, MPI_COMM_WORLD);
    }
  }

  // -------------------------------------------------------------------
  // Rank 0 collects all maxima and prints final result
  // -------------------------------------------------------------------
  if (rank == 0)
  {
    int sender_count = P - D1;
    double *final_data_D1 = (double *)malloc(sender_count * sizeof(double));
    double *final_data_D2 = (double *)malloc(sender_count * sizeof(double));
    for (int i = 0; i < sender_count; i++)
    {
      MPI_Recv(&final_data_D1[i], 1, MPI_DOUBLE, i, TAG_FINAL, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      if (i <= P - 1 - D2){
        MPI_Recv(&final_data_D2[i], 1, MPI_DOUBLE, i, TAG_FINAL, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      }
    }

    double max_D1 = -INFINITY, max_D2 = -INFINITY;
    for (int i = 0; i < sender_count; i++)
    {
      if (final_data_D1[i] > max_D1)
        max_D1 = final_data_D1[i];
      if (i <= P - 1 - D2){
        if (final_data_D2[i] > max_D2)
         max_D2 = final_data_D2[i];
      }
    }

    free(final_data_D1);
    free(final_data_D2);

    end_time = MPI_Wtime();
    elapsed_time = end_time - start_time;

    printf("%lf %lf %lf\n", max_D1, max_D2, elapsed_time);
  }

  // -------------------------------------------------------------------
  // Memory cleanup and MPI shutdown
  // -------------------------------------------------------------------
  
  free(data_received);
  free(data_at_D1);
  free(data_at_D2);
  free(buffer_updated_for_D1);
  free(buffer_updated_for_D2);

  MPI_Finalize();
  return 0;
}
