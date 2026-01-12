// example.cpp - Demonstrates usage of hypernest.hpp

#include "hypernest.hpp"
#include <iostream>
#include <cassert>

using namespace hypernest;

void test_flat_nestor() {
    std::cout << "=== Testing FlatNestor ===" << std::endl;
    
    // Create a flat nestor (special case - single tuple)
    FlatNestor<double> flat1{1.0, 2.0, 3.0, 4.0, 5.0};
    
    assert(flat1.is_flat() == true);
    assert(flat1.is_rooted() == false);
    assert(flat1.depth() == 0);
    assert(flat1.size() == 5);
    
    std::cout << "FlatNestor size: " << flat1.size() << std::endl;
    std::cout << "FlatNestor depth: " << flat1.depth() << std::endl;
    std::cout << "FlatNestor elements: ";
    for (const auto& val : flat1) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    
    // Test factory function
    auto flat2 = make_flat<double>({10.0, 20.0, 30.0});
    assert(flat2->size() == 3);
    assert((*flat2)[0] == 10.0);
    
    std::cout << "✓ FlatNestor tests passed" << std::endl << std::endl;
}

void test_rooted_nestor() {
    std::cout << "=== Testing RootedMetagraphNestor ===" << std::endl;
    
    // Create root node
    RootedMetagraphNestor<double>::RootNode root(1, {0.5, 0.5});
    
    // Create a rooted nestor with nested structure
    auto nestor = std::make_shared<RootedMetagraphNestor<double>>(root);
    
    assert(nestor->is_flat() == false);
    assert(nestor->is_rooted() == true);
    assert(nestor->depth() == 1);
    assert(nestor->size() == 0); // No children yet
    
    // Add flat children (leaf nodes)
    nestor->add_child(make_flat<double>({1.0, 2.0, 3.0}));
    nestor->add_child(make_flat<double>({4.0, 5.0}));
    
    assert(nestor->size() == 2);
    assert(nestor->depth() == 1);
    
    std::cout << "RootedMetagraphNestor depth: " << nestor->depth() << std::endl;
    std::cout << "RootedMetagraphNestor children: " << nestor->size() << std::endl;
    std::cout << "Total nodes: " << nestor->total_nodes() << std::endl;
    std::cout << "Embedding dimension: " << nestor->embedding_dimension() << std::endl;
    
    std::cout << "✓ RootedMetagraphNestor tests passed" << std::endl << std::endl;
}

void test_nested_structure() {
    std::cout << "=== Testing Nested Structure ===" << std::endl;
    
    // Create a deeply nested structure demonstrating structural nesting
    // Root
    //  ├─ FlatNestor [1, 2, 3]
    //  └─ RootedMetagraphNestor
    //      ├─ FlatNestor [4, 5]
    //      └─ FlatNestor [6, 7, 8]
    
    RootedMetagraphNestor<double>::RootNode root1(1);
    auto root_nestor = std::make_shared<RootedMetagraphNestor<double>>(root1);
    
    // Add a flat child
    root_nestor->add_child(make_flat<double>({1.0, 2.0, 3.0}));
    
    // Add a nested rooted child
    RootedMetagraphNestor<double>::RootNode root2(2);
    auto nested_nestor = std::make_shared<RootedMetagraphNestor<double>>(root2);
    nested_nestor->add_child(make_flat<double>({4.0, 5.0}));
    nested_nestor->add_child(make_flat<double>({6.0, 7.0, 8.0}));
    
    root_nestor->add_child(nested_nestor);
    
    // Verify structural properties
    assert(root_nestor->depth() == 2); // Two levels deep
    assert(root_nestor->size() == 2); // Two direct children
    assert(root_nestor->total_nodes() == 5); // Root + flat + nested_root + 2 flats
    
    std::cout << "Nested structure depth: " << root_nestor->depth() << std::endl;
    std::cout << "Direct children: " << root_nestor->size() << std::endl;
    std::cout << "Total nodes in hierarchy: " << root_nestor->total_nodes() << std::endl;
    
    // Verify children are actual Nestor instances (structural, not simulated)
    auto children = root_nestor->children();
    assert(children.size() == 2);
    assert(children[0]->is_flat() == true);
    assert(children[1]->is_rooted() == true);
    
    std::cout << "Child 0 is flat: " << children[0]->is_flat() << std::endl;
    std::cout << "Child 1 is rooted: " << children[1]->is_rooted() << std::endl;
    
    // Test flattening
    auto flat_data = flatten(*root_nestor);
    std::cout << "Flattened data: ";
    for (const auto& val : flat_data) {
        std::cout << val << " ";
    }
    std::cout << std::endl;
    
    std::cout << "✓ Nested structure tests passed" << std::endl << std::endl;
}

void test_factory_functions() {
    std::cout << "=== Testing Factory Functions ===" << std::endl;
    
    // Test make_flat
    auto flat = make_flat<int>({1, 2, 3, 4, 5});
    assert(flat->size() == 5);
    assert((*flat)[2] == 3);
    
    // Test make_rooted
    auto rooted = make_rooted<int>(42);
    assert(rooted->root().id == 42);
    assert(rooted->is_rooted() == true);
    
    // Test make_rooted with children
    RootedMetagraphNestor<int>::RootNode root(1);
    std::vector<std::shared_ptr<Nestor<int>>> children;
    children.push_back(make_flat<int>({10, 20}));
    auto rooted2 = make_rooted<int>(root, children);
    assert(rooted2->size() == 1);
    
    std::cout << "✓ Factory function tests passed" << std::endl << std::endl;
}

void test_utility_functions() {
    std::cout << "=== Testing Utility Functions ===" << std::endl;
    
    FlatNestor<double> flat{1.0, 2.0, 3.0};
    assert(get_depth(flat) == 0);
    assert(get_size(flat) == 3);
    assert(is_flat(flat) == true);
    assert(is_rooted(flat) == false);
    
    RootedMetagraphNestor<double>::RootNode root(1);
    RootedMetagraphNestor<double> rooted(root);
    assert(get_depth(rooted) == 1);
    assert(is_flat(rooted) == false);
    assert(is_rooted(rooted) == true);
    
    std::cout << "✓ Utility function tests passed" << std::endl << std::endl;
}

int main() {
    std::cout << "hypernest.hpp - Rooted Metagraph Nestors Example" << std::endl;
    std::cout << "=================================================" << std::endl << std::endl;
    
    try {
        test_flat_nestor();
        test_rooted_nestor();
        test_nested_structure();
        test_factory_functions();
        test_utility_functions();
        
        std::cout << "=== All tests passed! ===" << std::endl;
        std::cout << std::endl;
        std::cout << "Key features demonstrated:" << std::endl;
        std::cout << "  ✓ Flat tensors as special case (single tuple)" << std::endl;
        std::cout << "  ✓ Rooted Metagraph Nestors (generalized nested embeddings)" << std::endl;
        std::cout << "  ✓ Structural nesting (children are actual Nestor instances)" << std::endl;
        std::cout << "  ✓ Typed hypergraph tensors (Nestors)" << std::endl;
        std::cout << "  ✓ C++11 compatible header-only implementation" << std::endl;
        
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
