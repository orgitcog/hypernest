# hypernest.hpp

A **header-only C++11 library** for nested tensor embeddings as **Rooted Metagraph Nestors** (typed hypergraph tensors).

## Features

- **Single, self-contained header file** - Just include `hypernest.hpp`
- **Structural nesting** - Nested tensors are real nested structures, not simulated
- **Flat tensors as special case** - Single tuple representation
- **Rooted Metagraph Nestors** - Generalized nested embeddings
- **Typed hypergraph tensors (Nestors)** - Type-safe tensor operations
- **C++11 compatible** - Works with modern C++ compilers

## Core Concepts

### Nestor

The base class for all typed hypergraph tensors. Provides:
- `depth()` - Nesting depth of the structure
- `size()` - Number of direct children or elements
- `is_flat()` - Check if this is a flat tensor
- `is_rooted()` - Check if this is a rooted metagraph
- `children()` - Access structural child nestors

### FlatNestor

Flat tensors are a **special case** representing a single tuple of values:
```cpp
FlatNestor<double> flat{1.0, 2.0, 3.0, 4.0, 5.0};
// depth() == 0, is_flat() == true
```

### RootedMetagraphNestor

Generalized nested embeddings with:
- A **root node** with ID and attributes
- **Structural children** (other Nestors - flat or rooted)
- Arbitrary nesting depth

```cpp
RootedMetagraphNestor<double>::RootNode root(1, {0.5, 0.5});
auto nestor = std::make_shared<RootedMetagraphNestor<double>>(root);
nestor->add_child(make_flat<double>({1.0, 2.0, 3.0}));
```

## Example Usage

```cpp
#include "hypernest.hpp"
using namespace hypernest;

// Create a flat nestor (single tuple)
auto flat = make_flat<double>({1.0, 2.0, 3.0});

// Create a rooted metagraph nestor
RootedMetagraphNestor<double>::RootNode root(1);
auto nested = std::make_shared<RootedMetagraphNestor<double>>(root);

// Add children (structural nesting)
nested->add_child(make_flat<double>({4.0, 5.0}));
nested->add_child(make_flat<double>({6.0, 7.0, 8.0}));

// Query structure
std::cout << "Depth: " << nested->depth() << std::endl;
std::cout << "Total nodes: " << nested->total_nodes() << std::endl;
std::cout << "Embedding dimension: " << nested->embedding_dimension() << std::endl;

// Flatten the structure
auto flat_data = flatten(*nested);
```

## Building the Example

```bash
g++ -std=c++11 -Wall -Wextra -o example example.cpp
./example
```

## Design Principles

1. **Structural, not simulated** - Nested tensors are actual nested data structures, not flattened arrays with shape metadata
2. **Type safety** - Template-based design for compile-time type checking
3. **Minimal overhead** - Header-only, no external dependencies
4. **Flexible nesting** - Arbitrary depth and branching in metagraph structures
5. **C++11 compliance** - Works with widely-available C++11 compilers

## API Reference

### Factory Functions

- `make_flat<T>(initializer_list)` - Create flat nestor from list
- `make_flat<T>(vector)` - Create flat nestor from vector
- `make_flat<T>(size, value)` - Create flat nestor with size and default value
- `make_rooted<T>(root)` - Create rooted nestor with root node
- `make_rooted<T>(root, children)` - Create rooted nestor with children

### Utility Functions

- `get_depth(nestor)` - Get nesting depth
- `get_size(nestor)` - Get size (children or elements)
- `is_flat(nestor)` - Check if flat
- `is_rooted(nestor)` - Check if rooted
- `flatten(nestor)` - Flatten to vector
- `traverse(nestor, func)` - Depth-first traversal

## License

See repository for license information.
