#ifndef HYPERNEST_HPP
#define HYPERNEST_HPP

// hypernest.hpp - A header-only C++11 library for nested tensor embeddings
// as Rooted Metagraph Nestors (typed hypergraph tensors)

#include <vector>
#include <memory>
#include <type_traits>
#include <stdexcept>
#include <initializer_list>
#include <algorithm>
#include <numeric>

namespace hypernest {

// Forward declarations
template<typename T>
class Nestor;

template<typename T>
class FlatNestor;

template<typename T>
class RootedMetagraphNestor;

// =============================================================================
// Type traits for Nestor detection
// =============================================================================

namespace detail {
    template<typename T>
    struct is_nestor : std::false_type {};
    
    template<typename T>
    struct is_nestor<Nestor<T>> : std::true_type {};
    
    template<typename T>
    struct is_nestor<FlatNestor<T>> : std::true_type {};
    
    template<typename T>
    struct is_nestor<RootedMetagraphNestor<T>> : std::true_type {};
} // namespace detail

// =============================================================================
// Nestor - Base typed hypergraph tensor
// =============================================================================

template<typename T>
class Nestor {
public:
    using value_type = T;
    using size_type = std::size_t;
    
    virtual ~Nestor() = default;
    
    // Core structural properties
    virtual size_type depth() const = 0;
    virtual size_type size() const = 0;
    virtual bool is_flat() const = 0;
    virtual bool is_rooted() const = 0;
    
    // Structural nesting - children are actual Nestor instances
    virtual std::vector<std::shared_ptr<Nestor<T>>> children() const = 0;
    
protected:
    Nestor() = default;
};

// =============================================================================
// FlatNestor - Flat tensor as special case of single tuple
// =============================================================================

template<typename T>
class FlatNestor : public Nestor<T> {
public:
    using typename Nestor<T>::value_type;
    using typename Nestor<T>::size_type;
    
    // Default constructor
    FlatNestor() : data_() {}
    
    // Constructor from size
    explicit FlatNestor(size_type size) : data_(size) {}
    
    // Constructor from size and initial value
    FlatNestor(size_type size, const T& value) : data_(size, value) {}
    
    // Constructor from initializer list
    FlatNestor(std::initializer_list<T> init) : data_(init) {}
    
    // Constructor from vector
    explicit FlatNestor(const std::vector<T>& data) : data_(data) {}
    
    // Constructor from vector (move)
    explicit FlatNestor(std::vector<T>&& data) : data_(std::move(data)) {}
    
    // Copy constructor
    FlatNestor(const FlatNestor& other) : data_(other.data_) {}
    
    // Move constructor
    FlatNestor(FlatNestor&& other) noexcept : data_(std::move(other.data_)) {}
    
    // Copy assignment
    FlatNestor& operator=(const FlatNestor& other) {
        if (this != &other) {
            data_ = other.data_;
        }
        return *this;
    }
    
    // Move assignment
    FlatNestor& operator=(FlatNestor&& other) noexcept {
        if (this != &other) {
            data_ = std::move(other.data_);
        }
        return *this;
    }
    
    // Nestor interface implementation
    size_type depth() const override { return 0; }
    size_type size() const override { return data_.size(); }
    bool is_flat() const override { return true; }
    bool is_rooted() const override { return false; }
    
    std::vector<std::shared_ptr<Nestor<T>>> children() const override {
        return {}; // Flat nestors have no children
    }
    
    // Data access
    T& operator[](size_type idx) { return data_[idx]; }
    const T& operator[](size_type idx) const { return data_[idx]; }
    
    T& at(size_type idx) {
        if (idx >= data_.size()) {
            throw std::out_of_range("FlatNestor index out of range");
        }
        return data_[idx];
    }
    
    const T& at(size_type idx) const {
        if (idx >= data_.size()) {
            throw std::out_of_range("FlatNestor index out of range");
        }
        return data_[idx];
    }
    
    // Vector-like operations
    void push_back(const T& value) { data_.push_back(value); }
    void push_back(T&& value) { data_.push_back(std::move(value)); }
    void resize(size_type new_size) { data_.resize(new_size); }
    void resize(size_type new_size, const T& value) { data_.resize(new_size, value); }
    void clear() { data_.clear(); }
    bool empty() const { return data_.empty(); }
    
    // Iterators
    typename std::vector<T>::iterator begin() { return data_.begin(); }
    typename std::vector<T>::iterator end() { return data_.end(); }
    typename std::vector<T>::const_iterator begin() const { return data_.begin(); }
    typename std::vector<T>::const_iterator end() const { return data_.end(); }
    typename std::vector<T>::const_iterator cbegin() const { return data_.cbegin(); }
    typename std::vector<T>::const_iterator cend() const { return data_.cend(); }
    
    // Direct data access
    const std::vector<T>& data() const { return data_; }
    std::vector<T>& data() { return data_; }
    
private:
    std::vector<T> data_;
};

// =============================================================================
// RootedMetagraphNestor - Generalized nested embeddings
// =============================================================================

template<typename T>
class RootedMetagraphNestor : public Nestor<T> {
public:
    using typename Nestor<T>::value_type;
    using typename Nestor<T>::size_type;
    using child_type = std::shared_ptr<Nestor<T>>;
    
    // Root node identifier
    struct RootNode {
        size_type id;
        std::vector<T> attributes;
        
        RootNode() : id(0) {}
        explicit RootNode(size_type node_id) : id(node_id) {}
        RootNode(size_type node_id, const std::vector<T>& attrs) 
            : id(node_id), attributes(attrs) {}
    };
    
    // Default constructor - creates empty rooted nestor
    RootedMetagraphNestor() : root_(), children_() {}
    
    // Constructor with root node
    explicit RootedMetagraphNestor(const RootNode& root) 
        : root_(root), children_() {}
    
    // Constructor with root and children
    RootedMetagraphNestor(const RootNode& root, 
                          const std::vector<child_type>& children)
        : root_(root), children_(children) {}
    
    // Constructor with root and children (move)
    RootedMetagraphNestor(const RootNode& root, 
                          std::vector<child_type>&& children)
        : root_(root), children_(std::move(children)) {}
    
    // Copy constructor
    RootedMetagraphNestor(const RootedMetagraphNestor& other)
        : root_(other.root_), children_(other.children_) {}
    
    // Move constructor
    RootedMetagraphNestor(RootedMetagraphNestor&& other) noexcept
        : root_(std::move(other.root_)), children_(std::move(other.children_)) {}
    
    // Copy assignment
    RootedMetagraphNestor& operator=(const RootedMetagraphNestor& other) {
        if (this != &other) {
            root_ = other.root_;
            children_ = other.children_;
        }
        return *this;
    }
    
    // Move assignment
    RootedMetagraphNestor& operator=(RootedMetagraphNestor&& other) noexcept {
        if (this != &other) {
            root_ = std::move(other.root_);
            children_ = std::move(other.children_);
        }
        return *this;
    }
    
    // Nestor interface implementation
    size_type depth() const override {
        if (children_.empty()) {
            return 1;
        }
        size_type max_child_depth = 0;
        for (const auto& child : children_) {
            if (child) {
                max_child_depth = std::max(max_child_depth, child->depth());
            }
        }
        return 1 + max_child_depth;
    }
    
    size_type size() const override {
        return children_.size();
    }
    
    bool is_flat() const override {
        return false;
    }
    
    bool is_rooted() const override {
        return true;
    }
    
    // Structural nesting - returns actual child Nestor instances
    std::vector<child_type> children() const override {
        return children_;
    }
    
    // Root access
    const RootNode& root() const { return root_; }
    RootNode& root() { return root_; }
    
    // Child management
    void add_child(const child_type& child) {
        children_.push_back(child);
    }
    
    void add_child(child_type&& child) {
        children_.push_back(std::move(child));
    }
    
    child_type& operator[](size_type idx) {
        return children_[idx];
    }
    
    const child_type& operator[](size_type idx) const {
        return children_[idx];
    }
    
    child_type& at(size_type idx) {
        if (idx >= children_.size()) {
            throw std::out_of_range("RootedMetagraphNestor index out of range");
        }
        return children_[idx];
    }
    
    const child_type& at(size_type idx) const {
        if (idx >= children_.size()) {
            throw std::out_of_range("RootedMetagraphNestor index out of range");
        }
        return children_[idx];
    }
    
    // Metagraph operations
    size_type total_nodes() const {
        size_type count = 1; // Count the root
        for (const auto& child : children_) {
            if (child) {
                if (child->is_rooted()) {
                    auto rooted = std::dynamic_pointer_cast<RootedMetagraphNestor<T>>(child);
                    if (rooted) {
                        count += rooted->total_nodes();
                    }
                } else {
                    count += 1; // Leaf node
                }
            }
        }
        return count;
    }
    
    // Embedding dimension (total leaf elements across all nested structures)
    size_type embedding_dimension() const {
        size_type dim = root_.attributes.size();
        for (const auto& child : children_) {
            if (child) {
                if (child->is_flat()) {
                    dim += child->size();
                } else if (child->is_rooted()) {
                    auto rooted = std::dynamic_pointer_cast<RootedMetagraphNestor<T>>(child);
                    if (rooted) {
                        dim += rooted->embedding_dimension();
                    }
                }
            }
        }
        return dim;
    }
    
    // Clear all children
    void clear() {
        children_.clear();
    }
    
    bool empty() const {
        return children_.empty();
    }
    
private:
    RootNode root_;
    std::vector<child_type> children_;
};

// =============================================================================
// Factory functions for convenient construction
// =============================================================================

// Create a flat nestor
template<typename T>
std::shared_ptr<FlatNestor<T>> make_flat(std::initializer_list<T> init) {
    return std::make_shared<FlatNestor<T>>(init);
}

template<typename T>
std::shared_ptr<FlatNestor<T>> make_flat(const std::vector<T>& data) {
    return std::make_shared<FlatNestor<T>>(data);
}

template<typename T>
std::shared_ptr<FlatNestor<T>> make_flat(std::vector<T>&& data) {
    return std::make_shared<FlatNestor<T>>(std::move(data));
}

template<typename T>
std::shared_ptr<FlatNestor<T>> make_flat(typename FlatNestor<T>::size_type size, 
                                          const T& value = T()) {
    return std::make_shared<FlatNestor<T>>(size, value);
}

// Create a rooted metagraph nestor
template<typename T>
std::shared_ptr<RootedMetagraphNestor<T>> make_rooted(
    const typename RootedMetagraphNestor<T>::RootNode& root) {
    return std::make_shared<RootedMetagraphNestor<T>>(root);
}

template<typename T>
std::shared_ptr<RootedMetagraphNestor<T>> make_rooted(
    const typename RootedMetagraphNestor<T>::RootNode& root,
    const std::vector<std::shared_ptr<Nestor<T>>>& children) {
    return std::make_shared<RootedMetagraphNestor<T>>(root, children);
}

template<typename T>
std::shared_ptr<RootedMetagraphNestor<T>> make_rooted(
    typename RootedMetagraphNestor<T>::size_type root_id = 0) {
    return std::make_shared<RootedMetagraphNestor<T>>(
        typename RootedMetagraphNestor<T>::RootNode(root_id));
}

// =============================================================================
// Utility functions for working with nestors
// =============================================================================

// Get total depth of a nestor hierarchy
template<typename T>
typename Nestor<T>::size_type get_depth(const Nestor<T>& nestor) {
    return nestor.depth();
}

// Get total number of elements (for flat nestors) or nodes (for rooted nestors)
template<typename T>
typename Nestor<T>::size_type get_size(const Nestor<T>& nestor) {
    return nestor.size();
}

// Check if a nestor is flat
template<typename T>
bool is_flat(const Nestor<T>& nestor) {
    return nestor.is_flat();
}

// Check if a nestor is rooted
template<typename T>
bool is_rooted(const Nestor<T>& nestor) {
    return nestor.is_rooted();
}

// Traverse all nodes in a rooted nestor (depth-first)
template<typename T, typename Func>
void traverse(const RootedMetagraphNestor<T>& nestor, Func&& func) {
    func(nestor);
    for (const auto& child : nestor.children()) {
        if (child && child->is_rooted()) {
            auto rooted = std::dynamic_pointer_cast<RootedMetagraphNestor<T>>(child);
            if (rooted) {
                traverse(*rooted, std::forward<Func>(func));
            }
        }
    }
}

// Flatten a nested structure into a single vector (for numeric types)
template<typename T>
std::vector<T> flatten(const Nestor<T>& nestor) {
    std::vector<T> result;
    
    if (nestor.is_flat()) {
        const auto* flat = dynamic_cast<const FlatNestor<T>*>(&nestor);
        if (flat) {
            result = flat->data();
        }
    } else if (nestor.is_rooted()) {
        const auto* rooted = dynamic_cast<const RootedMetagraphNestor<T>*>(&nestor);
        if (rooted) {
            // Add root attributes
            const auto& attrs = rooted->root().attributes;
            result.insert(result.end(), attrs.begin(), attrs.end());
            
            // Recursively flatten children
            for (const auto& child : rooted->children()) {
                if (child) {
                    auto child_flat = flatten(*child);
                    result.insert(result.end(), child_flat.begin(), child_flat.end());
                }
            }
        }
    }
    
    return result;
}

} // namespace hypernest

#endif // HYPERNEST_HPP
