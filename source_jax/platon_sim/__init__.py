"""PLATON 7 as our simulator (slice 017). Importing PLATON changes JAX for the whole process (x64 off, matmul precision, XLA flags):
use this package only in generator processes, never in a trainer."""
