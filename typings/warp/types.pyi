from warp import _Vector

# makes a vector type of any length, for local memory in a kernel: `row = types.vector(length=96, dtype=float)`
def vector[S](length: int, dtype: type[S]) -> type[_Vector[S]]: ...
