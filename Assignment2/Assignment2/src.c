#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


/* MACRO: IDX(z, y, x)
 * Flattens 3D coordinates into a 1D array index. 
 * Using a 1D contiguous array guarantees optimal CPU cache locality and 
 * eliminates the pointer-chasing overhead associated with double*** arrays.*/
#define IDX(z,y,x) ((long)(z)*LAYER_SIZE + (long)(y)*ROW_SIZE + (x))

int main(int argc, char *argv[])
{
  MPI_Init(&argc, &argv);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  /* checking whether given input is valid*/
  if (argc != 13) {
    if (rank == 0) printf("Usage: d ppn px py pz nx ny nz T seed F isovaluevalue\n");
    MPI_Finalize(); return 0;
  }

  int d   = atoi(argv[1]);
  int ppn = atoi(argv[2]); (void)ppn; 
  int px  = atoi(argv[3]), py = atoi(argv[4]), pz = atoi(argv[5]);
  int nx  = atoi(argv[6]), ny = atoi(argv[7]), nz = atoi(argv[8]);
  int T   = atoi(argv[9]), seed = atoi(argv[10]), F = atoi(argv[11]);
  double isovalue = atof(argv[12]);

  /* Halo depth derived from stencil size (d=7 -> halo_depth=1; d=13 -> halo_depth=2) */
  int halo_depth = (d - 1) / 6; 

  /* Process coordinates in the 3-D process grid */
  int rx = rank % px;
  int ry = (rank / px) % py;
  int rz = rank / (px * py);

  /* Face neighbours; MPI_PROC_NULL at global boundary */
  int nbr[6] = {
    (rx > 0)    ? rank - 1     : MPI_PROC_NULL,  /* west  -x */
    (rx < px-1) ? rank + 1     : MPI_PROC_NULL,  /* east  +x */
    (ry > 0)    ? rank - px    : MPI_PROC_NULL,  /* south -y */
    (ry < py-1) ? rank + px    : MPI_PROC_NULL,  /* north +y */
    (rz > 0)    ? rank - px*py : MPI_PROC_NULL,  /* back  -z */
    (rz < pz-1) ? rank + px*py : MPI_PROC_NULL   /* front +z */
  };

  /* Local array dimensions, expanded by 2 * halo depth to accommodate boundary data of neighboring processes after halo exchange */
  int NX = nx+2*halo_depth, NY = ny+2*halo_depth, NZ = nz+2*halo_depth;
  long ROW_SIZE = NX;
  long LAYER_SIZE = (long)NX * NY;
  long VOL = (long)NX * NY * NZ;

  /* Global domain size for stencil/isovalue boundary guards */
  int PX = px*nx, PY = py*ny, PZ = pz*nz;

  double *current_vals = calloc((long)F * VOL, sizeof(double));
  double *modified_vals = calloc((long)F * VOL, sizeof(double));

  /* Initialisation of data(current_vals) ramdomly based on rank.
    * If rank increases the probability of vals being high is also increases*/
  srand(seed);
  for (int f = 0; f < F; f++)

    for (long j = 0; j < (long)nx*ny*nz; j++) {

      int x = (int)(j % nx) + halo_depth;
      int y = (int)((j / nx) % ny) + halo_depth;
      int z = (int)(j / ((long)nx*ny)) + halo_depth;

      current_vals[f*VOL + IDX(z,y,x)] = (double)rand()*(rank+1)/(110426.0+f+j);
    }

  /* Halo buffers: pack interior-only slices so recv regions are disjoint
     * across all 3 directions — eliminates corner/edge race condition.
     * x-face: ny*nz interior yz points × halo_depth × F fields
     * y-face: nx*nz interior xz points × halo_depth × F fields
     * z-face: nx*ny interior xy points × halo_depth × F fields*/
  long xsz = (long)F * ny * nz * halo_depth;
  long ysz = (long)F * nx * nz * halo_depth;
  long zsz = (long)F * nx * ny * halo_depth;

  double *send_left = malloc(xsz*sizeof(double)), *recv_left = malloc(xsz*sizeof(double));
  double *send_right = malloc(xsz*sizeof(double)), *recv_right = malloc(xsz*sizeof(double));
  double *send_down = malloc(ysz*sizeof(double)), *recv_down = malloc(ysz*sizeof(double));
  double *send_up = malloc(ysz*sizeof(double)), *recv_up = malloc(ysz*sizeof(double));
  double *send_back = malloc(zsz*sizeof(double)), *recv_back = malloc(zsz*sizeof(double));
  double *send_front = malloc(zsz*sizeof(double)), *recv_front = malloc(zsz*sizeof(double));

  long *local_count = calloc(F, sizeof(long));
  long *global_count = calloc(F, sizeof(long));
  long *all  = (rank == 0) ? malloc((long)T*F*sizeof(long)) : NULL;

  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();

  /* ========================= TIME LOOP ========================= */
  for (int t = 0; t < T; t++) {

    /* STEP 1: Gather the boundary data we need to share with our neighbors and pack 
         * it into our flat arrays so it's ready to be sent over the network. */
    long c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int z = halo_depth; z < nz+halo_depth; z++)

        for (int y = halo_depth; y < ny+halo_depth; y++) {

          for (int x = 0; x < halo_depth; x++) send_left[c+x] = current_vals[field_offset+IDX(z,y,halo_depth+x)];

          for (int x = 0; x < halo_depth; x++) send_right[c+x] = current_vals[field_offset+IDX(z,y,nx+x)];

          c += halo_depth;
        }
    }

    c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int z = halo_depth; z < nz+halo_depth; z++)

        for (int x = halo_depth; x < nx+halo_depth; x++) {

          for (int y = 0; y < halo_depth; y++) send_down[c+y] = current_vals[field_offset+IDX(z,halo_depth+y,x)];

          for (int y = 0; y < halo_depth; y++) send_up[c+y] = current_vals[field_offset+IDX(z,ny+y,x)];

          c += halo_depth;
        }
    }

    c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int y = halo_depth; y < ny+halo_depth; y++)

        for (int x = halo_depth; x < nx+halo_depth; x++) {

          for (int z = 0; z < halo_depth; z++) send_back[c+z] = current_vals[field_offset+IDX(halo_depth+z,y,x)];

          for (int z = 0; z < halo_depth; z++) send_front[c+z] = current_vals[field_offset+IDX(nz+z,y,x)];

          c += halo_depth;
        }
    }

    MPI_Request req[12]; int rc = 0;

    /* Start sending and receiving data in the background without pausing the rest of our program (Non-blocking communication) */
    MPI_Irecv(recv_left,(int)xsz,MPI_DOUBLE,nbr[0],1,MPI_COMM_WORLD,&req[rc++]);
    MPI_Irecv(recv_right,(int)xsz,MPI_DOUBLE,nbr[1],0,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_left,(int)xsz,MPI_DOUBLE,nbr[0],0,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_right,(int)xsz,MPI_DOUBLE,nbr[1],1,MPI_COMM_WORLD,&req[rc++]);

    MPI_Irecv(recv_down,(int)ysz,MPI_DOUBLE,nbr[2],3,MPI_COMM_WORLD,&req[rc++]);
    MPI_Irecv(recv_up,(int)ysz,MPI_DOUBLE,nbr[3],2,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_down,(int)ysz,MPI_DOUBLE,nbr[2],2,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_up,(int)ysz,MPI_DOUBLE,nbr[3],3,MPI_COMM_WORLD,&req[rc++]);

    MPI_Irecv(recv_back,(int)zsz,MPI_DOUBLE,nbr[4],5,MPI_COMM_WORLD,&req[rc++]);
    MPI_Irecv(recv_front,(int)zsz,MPI_DOUBLE,nbr[5],4,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_back,(int)zsz,MPI_DOUBLE,nbr[4],4,MPI_COMM_WORLD,&req[rc++]);
    MPI_Isend(send_front,(int)zsz,MPI_DOUBLE,nbr[5],5,MPI_COMM_WORLD,&req[rc++]);

    /* STEP 2: While the network is busy sending/receiving data, We start commputing stencils of 'inner' points of our grid. 
         * Because these inner points are far away from the borders, they don't need neighbor processes data */
    for (int f = 0; f < F; f++) {
      long field_offset = f * VOL;

      for (int z = halo_depth+halo_depth; z < nz; z++) {
        int global_z = rz*nz + (z-halo_depth);

        for (int y = halo_depth+halo_depth; y < ny; y++) {
          int global_y = ry*ny + (y-halo_depth);

          for (int x = halo_depth+halo_depth; x < nx; x++) {

            int global_x = rx*nx + (x-halo_depth);
            long flat_index = field_offset + IDX(z,y,x);
            double sum = current_vals[flat_index]; int m = 1;

            for (int k = 1; k <= halo_depth; k++) {
              if (global_x-k >= 0)  { sum += current_vals[flat_index-k];     m++; }
              if (global_x+k < PX)  { sum += current_vals[flat_index+k];     m++; }
              if (global_y-k >= 0)  { sum += current_vals[flat_index-k*ROW_SIZE]; m++; }
              if (global_y+k < PY)  { sum += current_vals[flat_index+k*ROW_SIZE]; m++; }
              if (global_z-k >= 0)  { sum += current_vals[flat_index-k*LAYER_SIZE]; m++; }
              if (global_z+k < PZ)  { sum += current_vals[flat_index+k*LAYER_SIZE]; m++; }
            }
            modified_vals[field_offset+IDX(z,y,x)] = sum / m;
          }
        }
      }
    }

    /* STEP 3: Wait for all halo messages; unpack into current_vals halos.
         * Unpack into interior-facing slots only; disjoint per direction. */
    MPI_Waitall(rc, req, MPI_STATUSES_IGNORE);

    c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int z = halo_depth; z < nz+halo_depth; z++)

        for (int y = halo_depth; y < ny+halo_depth; y++) {

          for (int x = 0; x < halo_depth; x++) current_vals[field_offset+IDX(z,y,x)] = recv_left[c+x];

          for (int x = 0; x < halo_depth; x++) current_vals[field_offset+IDX(z,y,nx+halo_depth+x)] = recv_right[c+x];

          c += halo_depth;
        }
    }

    c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int z = halo_depth; z < nz+halo_depth; z++)

        for (int x = halo_depth; x < nx+halo_depth; x++) {

          for (int y = 0; y < halo_depth; y++) current_vals[field_offset+IDX(z,y,x)] = recv_down[c+y];

          for (int y = 0; y < halo_depth; y++) current_vals[field_offset+IDX(z,ny+halo_depth+y,x)] = recv_up[c+y];

          c += halo_depth;
        }
    }

    c = 0;
    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int y = halo_depth; y < ny+halo_depth; y++)

        for (int x = halo_depth; x < nx+halo_depth; x++) {

          for (int z = 0; z < halo_depth; z++) current_vals[field_offset+IDX(z,y,x)] = recv_back[c+z];

          for (int z = 0; z < halo_depth; z++) current_vals[field_offset+IDX(nz+halo_depth+z,y,x)] = recv_front[c+z];

          c += halo_depth;
        }
    }

    /* STEP 4: Now we have the neighbor processes data required for stencil computation.
         * we can compute stencils for the points near the borders of our grid.
         * We skip all the inner points because we already calculated them during Step 2. */

    for (int f = 0; f < F; f++) {

      long field_offset = f * VOL;

      for (int z = halo_depth; z < nz+halo_depth; z++) {

        int global_z = rz*nz + (z-halo_depth);
        int bz = (z-halo_depth < halo_depth || z-halo_depth >= nz-halo_depth);

        for (int y = halo_depth; y < ny+halo_depth; y++) {

          int global_y = ry*ny + (y-halo_depth);
          int by = (y-halo_depth < halo_depth || y-halo_depth >= ny-halo_depth);

          for (int x = halo_depth; x < nx+halo_depth; x++) {

            if (!bz && !by && !(x-halo_depth < halo_depth || x-halo_depth >= nx-halo_depth)) continue;

            int global_x = rx*nx + (x-halo_depth);
            long flat_index = field_offset + IDX(z,y,x);
            double sum = current_vals[flat_index]; int m = 1;

            for (int k = 1; k <= halo_depth; k++) {
              if (global_x-k >= 0)  { sum += current_vals[flat_index-k];     m++; }
              if (global_x+k < PX)  { sum += current_vals[flat_index+k];     m++; }
              if (global_y-k >= 0)  { sum += current_vals[flat_index-k*ROW_SIZE]; m++; }
              if (global_y+k < PY)  { sum += current_vals[flat_index+k*ROW_SIZE]; m++; }
              if (global_z-k >= 0)  { sum += current_vals[flat_index-k*LAYER_SIZE]; m++; }
              if (global_z+k < PZ)  { sum += current_vals[flat_index+k*LAYER_SIZE]; m++; }
            }

            modified_vals[field_offset+IDX(z,y,x)] = sum / m;
          }
        }
      }
    }

    /* STEP 5: Here we are counting how many edges contains our target 'isovalue'. 
         * We only look forward (+x, +y, +z) so we don't accidentally double-count edges with our neighbors.
         * If we need to look into the halo (our neighbor's data),  we look at 'current_vals' because 'modified_vals' halos are zeroes( or grabage). */
    for (int f = 0; f < F; f++) local_count[f] = 0;

    for (int f = 0; f < F; f++) {
      long field_offset = f * VOL; long count = 0;

      for (int z = halo_depth; z < nz+halo_depth; z++) {
        int global_z = rz*nz + (z-halo_depth);

        for (int y = halo_depth; y < ny+halo_depth; y++) {
          int global_y = ry*ny + (y-halo_depth);

          for (int x = halo_depth; x < nx+halo_depth; x++) {

            int global_x = rx*nx + (x-halo_depth);
            double v = modified_vals[field_offset+IDX(z,y,x)];

            if (global_x+1 < PX) {
              if (x + 1 == nx+halo_depth) {
                if ((v-isovalue)*(current_vals[field_offset+IDX(z,y,x+1)]-isovalue) < 0.0) count++;
              }
              else {
                if ((v-isovalue)*(modified_vals[field_offset+IDX(z,y,x+1)]-isovalue) < 0.0) count++;
              }
            }
            if (global_y+1 < PY) {
              if (y + 1 == ny+halo_depth) {
                if ((v-isovalue)*(current_vals[field_offset+IDX(z,y+1,x)]-isovalue) < 0.0) count++;
              }
              else {
                if ((v-isovalue)*(modified_vals[field_offset+IDX(z,y+1,x)]-isovalue) < 0.0) count++;
              }
            }
            if (global_z+1 < PZ) {
              if (z + 1 == nz+halo_depth) {
                if ((v-isovalue)*(current_vals[field_offset+IDX(z+1,y,x)]-isovalue) < 0.0) count++;
              }
              else {
                if ((v-isovalue)*(modified_vals[field_offset+IDX(z+1,y,x)]-isovalue) < 0.0) count++;
              }
            }
          }
        }
      }
      local_count[f] = count;
    }

    /* Add up all the local counts from every single process and give the grand total to rank 0 */
    MPI_Reduce(local_count, global_count, F, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
      for (int f = 0; f < F; f++) all[(long)t*F+f] = global_count[f];


    /* STEP 6: Swap the arrays for the next time step. Swapping pointers is basically instant, 
         * whereas copying all the actual data over will be slow. */
    { double *tmp = current_vals; current_vals = modified_vals; modified_vals = tmp; }

  }

  double elapsed = MPI_Wtime() - t0;

  /* Rank 0 is printing out the final gathered results */
  if (rank == 0) {
    for (int t = 0; t < T; t++) {
      for (int f = 0; f < F; f++) { if (f) printf(" "); printf("%ld", all[(long)t*F+f]); }
      printf("\n");
    }
    printf("%f\n", elapsed);
  }

  free(current_vals); free(modified_vals);
  free(send_left); free(recv_left); free(send_right); free(recv_right);
  free(send_down); free(recv_down); free(send_up); free(recv_up);
  free(send_back); free(recv_back); free(send_front); free(recv_front);
  free(local_count); free(global_count);
  if (rank == 0) free(all);
  MPI_Finalize();
  return 0;
}
