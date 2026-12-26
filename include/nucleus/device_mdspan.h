/**
 *	Copyright (c) 2025 Wenchao Huang <physhuangwenchao@gmail.com>
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */
#pragma once

#include "fwd.h"
#include "device_span.h"
#include <limits>
#include <utility>

namespace NS_NAMESPACE::detail
{
	//!	@brief		Stores a fixed number of extents or strides in dimension order.
	template<typename IndexType, size_t Count> struct IndexStorage
	{
		IndexType	values_[Count]{};
	};

	//!	@brief		A fully static shape needs no per-object storage.
	template<typename IndexType> struct IndexStorage<IndexType, 0> {};
}

namespace NS_NAMESPACE::dev
{
	/*****************************************************************************
	********************    Extents<IndexType, Values...>    *********************
	*****************************************************************************/

	/**
	 *	@brief		Describes the dimensions of a multidimensional index space.
	 *	@tparam		IndexType - Integral type used for extents, indices and offsets.
	 *	@tparam		Values - Size of each dimension, or `dynamic_extent` for a runtime size.
	 *
	 *	@note		Dimensions are numbered from zero. Constructors accept either the
	 *				dynamic sizes in order or all sizes, including the fixed ones.
	 *				Sizes must be nonnegative, fit in `IndexType` and agree with the
	 *				corresponding static extents.
	 *	@code
	 *				using Shape = Extents<size_t, dynamic_extent, 3, dynamic_extent>;
	 *				Shape a(2, 4);
	 *				Shape b(2, 3, 4);	// Same shape as a.
	 *	@endcode
	 */
	template<typename IndexType, size_t... Values> class Extents : private detail::IndexStorage<IndexType, ((Values == dynamic_extent) + ... + 0)>
	{

	public:	// Type definitions.

		using rank_type = size_t;
		using index_type = IndexType;
		using size_type = std::make_unsigned_t<IndexType>;

	public:	// Observers.

		//!	@brief		Returns the total number of dimensions.
		NS_CUDA_CALLABLE static constexpr rank_type rank() noexcept { return sizeof...(Values); }

		//!	@brief		Returns the number of dimensions with a runtime size.
		NS_CUDA_CALLABLE static constexpr rank_type rank_dynamic() noexcept { return ((Values == dynamic_extent) + ... + 0); }

		/**
		 *	@brief		Returns the fixed size of a dimension, or `dynamic_extent`.
		 *	@param[in]	dim - Zero-based dimension index.
		 */
		NS_CUDA_CALLABLE static constexpr size_t static_extent(rank_type dim) noexcept
		{
			constexpr size_t sizes[] = { Values..., 0 };	// Keep the array well-formed for rank zero.

			return sizes[dim];
		}

		/**
		 *	@brief		Returns the size of a dimension.
		 *	@param[in]	dim - Zero-based dimension index.
		 */
		NS_CUDA_CALLABLE constexpr index_type extent(rank_type dim) const noexcept
		{
			if constexpr (rank_dynamic() == 0)
			{
				return static_cast<index_type>(static_extent(dim));
			}
			else if constexpr (rank_dynamic() == rank())
			{
				return this->values_[dim];
			}
			else
			{
				if (static_extent(dim) != dynamic_extent)
				{
					return static_cast<index_type>(static_extent(dim));
				}

				// Only dynamic dimensions occupy slots in the storage.
				rank_type slot = 0;

				for (rank_type i = 0; i < dim; ++i)
				{
					slot += (static_extent(i) == dynamic_extent);
				}

				return this->values_[slot];
			}
		}

	public:	// Constructors.

		//!	@brief		Initializes all dynamic extents to zero.
		constexpr Extents() noexcept = default;

		/**
		 *	@brief		Constructs a shape from individual sizes.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in dimension order.
		 */
		template<typename... Sizes> NS_CUDA_CALLABLE explicit constexpr Extents(Sizes... sizes) noexcept
			requires(sizeof...(Sizes) > 0 && (sizeof...(Sizes) == rank_dynamic() || sizeof...(Sizes) == rank()) && (std::is_convertible_v<Sizes, index_type> && ...))
		{
			const index_type values[] = { static_cast<index_type>(sizes)... };

			this->assign<sizeof...(Sizes)>(values);
		}

		//!	@brief		Copies dynamic sizes or all sizes from a fixed array.
		template<typename Size, size_t N> NS_CUDA_CALLABLE explicit(N != rank_dynamic()) constexpr Extents(const Size (&sizes)[N]) noexcept
			requires((N == rank_dynamic() || N == rank()) && std::is_convertible_v<Size, index_type>) { this->assign<N>(sizes); }

		//!	@brief		Copies dynamic sizes or all sizes from a fixed-extent device span.
		template<typename Size, size_t N> NS_CUDA_CALLABLE explicit(N != rank_dynamic()) constexpr Extents(Span<Size, N> sizes) noexcept
			requires((N == rank_dynamic() || N == rank()) && std::is_convertible_v<Size, index_type>) { this->assign<N>(sizes.data()); }

		/**
		 *	@brief		Converts a shape with compatible static extents.
		 *	@param[in]	rhs - Shape with the same rank and dimension sizes.
		 *	@note		Fixing a dynamic dimension or narrowing the index range requires an explicit conversion.
		 */
		template<typename OtherIndex, size_t... OtherValues> NS_CUDA_CALLABLE
		explicit(((Values != dynamic_extent && OtherValues == dynamic_extent) || ...) || std::numeric_limits<index_type>::digits < std::numeric_limits<OtherIndex>::digits)
		constexpr Extents(const Extents<OtherIndex, OtherValues...> & rhs) noexcept requires(sizeof...(OtherValues) == rank() && ((Values == OtherValues || Values == dynamic_extent || OtherValues == dynamic_extent) && ...))
		{
			if constexpr (rank_dynamic() > 0)
			{
				rank_type slot = 0;

				for (rank_type i = 0; i != rank(); ++i)
				{
					if (static_extent(i) == dynamic_extent)
					{
						this->values_[slot++] = static_cast<index_type>(rhs.extent(i));
					}
				}
			}
		}

		//!	@brief		Compares the ranks and sizes of two shapes, regardless of which dimensions are static.
		template<typename OtherIndex, size_t... OtherValues> NS_CUDA_CALLABLE constexpr bool operator==(const Extents<OtherIndex, OtherValues...> & rhs) const noexcept
		{
			if constexpr (rank() == sizeof...(OtherValues))
			{
				for (rank_type i = 0; i != rank(); ++i)
				{
					if (static_cast<size_t>(extent(i)) != static_cast<size_t>(rhs.extent(i)))
					{
						return false;
					}
				}
				return true;
			}
			else
			{
				return false;
			}
		}

	private:

		//!	@brief		Extracts the dynamic dimensions from a full or compact list of sizes.
		template<size_t N, typename Size> NS_CUDA_CALLABLE constexpr void assign(const Size * sizes) noexcept
		{
			if constexpr (rank_dynamic() > 0)
			{
				rank_type slot = 0;

				for (rank_type i = 0; i < N; ++i)
				{
					if (N == rank_dynamic() || static_extent(i) == dynamic_extent)
					{
						this->values_[slot++] = static_cast<index_type>(sizes[i]);
					}
				}
			}
		}
	};
}

namespace NS_NAMESPACE::detail
{
	//!	@brief		Expands a rank into one dynamic extent per dimension.
	template<typename IndexType, size_t Rank, size_t... Values> struct dynamic_extents : dynamic_extents<IndexType, Rank - 1, dynamic_extent, Values...> {};

	//!	@brief		Forms the fully dynamic shape, including the scalar case.
	template<typename IndexType, size_t... Values> struct dynamic_extents<IndexType, 0, Values...> { using type = dev::Extents<IndexType, Values...>; };

	template<typename Shape, typename Layout> class LayoutMapping;
}

namespace NS_NAMESPACE::dev
{
	/*****************************************************************************
	**********************    DExtents<IndexType, Rank>    ***********************
	*****************************************************************************/

	/**
	 *	@brief		A shape with a runtime size for every dimension.
	 *	@tparam		IndexType - Integral type used for extents, indices and offsets.
	 *	@tparam		Rank - Number of dimensions.
	 */
	template<typename IndexType, size_t Rank> using DExtents = typename detail::dynamic_extents<IndexType, Rank>::type;

	//!	@brief		Deduces one dynamic dimension for each supplied size.
	template<typename... Sizes> Extents(Sizes...) -> Extents<size_t, (static_cast<void>(sizeof(Sizes)), dynamic_extent)...>;

	/*****************************************************************************
	***************************    Layout Policies    ****************************
	*****************************************************************************/

	//!	@brief		Row-major layout. The rightmost dimension has unit stride.
	struct LayoutRight
	{
		//!	@brief		Maps a shape to consecutive elements with the last index varying fastest.
		template<typename Shape> using mapping = detail::LayoutMapping<Shape, LayoutRight>;
	};

	//!	@brief		Column-major layout. The leftmost dimension has unit stride.
	struct LayoutLeft
	{
		//!	@brief		Maps a shape to consecutive elements with the first index varying fastest.
		template<typename Shape> using mapping = detail::LayoutMapping<Shape, LayoutLeft>;
	};

	/**
	 *	@brief		Layout with an explicit stride in elements for each dimension.
	 *	@note		Strides must be positive and map distinct index tuples to distinct
	 *				offsets. For a pitched allocation, divide the pitch in bytes by
	 *				the element size to obtain the row stride.
	 *	@code
	 *				using Shape = DExtents<size_t, 2>;
	 *				LayoutStride::mapping<Shape> mapping(Shape(2, 3), { 5, 1 });
	 *				// The two rows occupy offsets [0, 2] and [5, 7].
	 *	@endcode
	 */
	struct LayoutStride
	{
		//!	@brief		Maps a shape to offsets using the supplied strides.
		template<typename Shape> using mapping = detail::LayoutMapping<Shape, LayoutStride>;
	};
}

namespace NS_NAMESPACE::detail
{
	//!	@brief		Extends a shape with one explicit element stride per dimension.
	template<typename Shape> struct StridedShape : Shape
	{
		//!	@brief		Copies the extents before the mapping supplies the strides.
		NS_CUDA_CALLABLE constexpr StridedShape(const Shape & extents) noexcept : Shape(extents) {}

		IndexStorage<typename Shape::index_type, Shape::rank()>	strides_;
	};

	//!	@brief		Packed mappings store only their shape.
	template<typename Shape, typename Layout> using layout_storage_t = std::conditional_t<std::is_same_v<Layout, dev::LayoutStride>, StridedShape<Shape>, Shape>;

	/*****************************************************************************
	*********************    LayoutMapping<Shape, Layout>    *********************
	*****************************************************************************/

	/**
	 *	@brief		Converts multidimensional indices to linear element offsets.
	 *	@tparam		Shape - A `dev::Extents` specialization.
	 *	@tparam		Layout - One of `dev::LayoutRight`, `dev::LayoutLeft` or `dev::LayoutStride`.
	 *	@note		Packed layouts derive their strides from the shape. Only
	 *				`dev::LayoutStride` stores the strides alongside the extents.
	 */
	template<typename Shape, typename Layout> class LayoutMapping : private layout_storage_t<Shape, Layout>
	{
		static constexpr bool has_explicit_strides = std::is_same_v<Layout, dev::LayoutStride>;

		using _Base = layout_storage_t<Shape, Layout>;

	public:	// Type definitions.

		using layout_type = Layout;
		using extents_type = Shape;
		using rank_type = typename Shape::rank_type;
		using size_type = typename Shape::size_type;
		using index_type = typename Shape::index_type;

	public:	// Constructors.

		//!	@brief		Constructs a packed mapping over the default shape.
		constexpr LayoutMapping() noexcept requires(!has_explicit_strides) = default;

		//!	@brief		Initializes explicit strides to the row-major strides of the default shape.
		NS_CUDA_CALLABLE constexpr LayoutMapping() noexcept requires(has_explicit_strides) : LayoutMapping(dev::LayoutRight::mapping<Shape>()) {}

		//!	@brief		Constructs a packed mapping from the given shape.
		NS_CUDA_CALLABLE constexpr LayoutMapping(const Shape & extents) noexcept requires(!has_explicit_strides) : _Base(extents) {}

		/**
		 *	@brief		Constructs a mapping with explicit strides.
		 *	@param[in]	extents - Size of each dimension.
		 *	@param[in]	strides - Distance in elements between adjacent indices of each dimension.
		 */
		template<typename Stride, size_t N> NS_CUDA_CALLABLE constexpr LayoutMapping(const Shape & extents, const Stride (&strides)[N]) noexcept
			requires(has_explicit_strides && N == Shape::rank() && std::is_convertible_v<Stride, index_type>) : _Base(extents) { this->assign(strides); }

		//!	@brief		Copies one stride per dimension from a device span.
		template<typename Stride> NS_CUDA_CALLABLE constexpr LayoutMapping(const Shape & extents, dev::Span<Stride, Shape::rank()> strides) noexcept
			requires(has_explicit_strides && std::is_convertible_v<Stride, index_type>) : _Base(extents) { this->assign(strides.data()); }

		/**
		 *	@brief		Converts a mapping with compatible extents.
		 *	@param[in]	rhs - Mapping whose element offsets are preserved.
		 *	@note		An explicit conversion from `dev::LayoutStride` to a packed layout
		 *				requires the source strides to match the destination layout.
		 */
		template<typename OtherShape, typename OtherLayout> NS_CUDA_CALLABLE
		explicit(!std::is_convertible_v<OtherShape, Shape> || (!has_explicit_strides && std::is_same_v<OtherLayout, dev::LayoutStride> && Shape::rank() > 0))
		constexpr LayoutMapping(const LayoutMapping<OtherShape, OtherLayout> & rhs) noexcept
			requires(std::is_constructible_v<Shape, OtherShape> && (has_explicit_strides || std::is_same_v<Layout, OtherLayout> ||
				std::is_same_v<OtherLayout, dev::LayoutStride> || Shape::rank() <= 1)) : _Base(rhs.extents())
		{
			if constexpr (has_explicit_strides && Shape::rank() > 0)
			{
				for (rank_type i = 0; i != Shape::rank(); ++i)
				{
					this->strides_.values_[i] = static_cast<index_type>(rhs.stride(i));
				}
			}
		}

	public:	// Observers.

		//!	@brief		Returns the shape of the index space.
		NS_CUDA_CALLABLE constexpr const extents_type & extents() const noexcept { return *this; }

		/**
		 *	@brief		Returns the distance in elements for a unit step in one dimension.
		 *	@param[in]	dim - Zero-based dimension index.
		 */
		NS_CUDA_CALLABLE constexpr index_type stride(rank_type dim) const noexcept requires(Shape::rank() > 0)
		{
			if constexpr (has_explicit_strides)
			{
				return this->strides_.values_[dim];
			}
			else
			{
				index_type result = 1;

				if constexpr (std::is_same_v<Layout, dev::LayoutRight>)
				{
					for (rank_type i = dim + 1; i < Shape::rank(); ++i)
					{
						result *= extents().extent(i);
					}
				}
				else
				{
					for (rank_type i = 0; i < dim; ++i)
					{
						result *= extents().extent(i);
					}
				}

				return result;
			}
		}

		//!	@brief		Returns a read-only span over the strides stored in this mapping.
		//!	@note		The returned span is valid only while the mapping is alive.
		NS_CUDA_CALLABLE constexpr dev::Span<const index_type, Shape::rank()> strides() const noexcept requires(has_explicit_strides)
		{
			if constexpr (Shape::rank() != 0)
				return this->strides_.values_;
			else
				return {};
		}

		/**
		 *	@brief		Returns the element offset of an index tuple.
		 *	@param[in]	indices - One zero-based index per dimension.
		 *	@note		A scalar has no indices and always maps to offset zero.
		 */
		template<typename... Indices> NS_CUDA_CALLABLE constexpr index_type operator()(Indices... indices) const noexcept
			requires(sizeof...(Indices) == Shape::rank() && (std::is_convertible_v<Indices, index_type> && ...))
		{
			index_type offset = 0;

			if constexpr (Shape::rank() > 0)
			{
				const index_type values[] = { static_cast<index_type>(indices)... };

				// Fold packed indices from the slowest dimension to the fastest.
				for (rank_type i = 0; i != Shape::rank(); ++i)
				{
					if constexpr (has_explicit_strides)
					{
						offset += values[i] * stride(i);
					}
					else
					{
						const rank_type dim = std::is_same_v<Layout, dev::LayoutRight> ? i : Shape::rank() - 1 - i;

						offset = offset * extents().extent(dim) + values[dim];
					}
				}
			}

			return offset;
		}

		/**
		 *	@brief		Returns the number of elements needed to cover all mapped offsets.
		 *	@note		Includes gaps between elements but excludes trailing padding.
		 *				An empty index space requires no storage.
		 */
		NS_CUDA_CALLABLE constexpr index_type required_span_size() const noexcept
		{
			index_type size = 1;

			for (rank_type i = 0; i != Shape::rank(); ++i)
			{
				const index_type count = extents().extent(i);

				if constexpr (has_explicit_strides && Shape::rank() > 0)
				{
					if (count == 0)
						return 0;

					size += (count - 1) * stride(i);
				}
				else
				{
					size *= count;
				}
			}

			return size;
		}

		//!	@brief		All supported layouts map distinct indices to distinct offsets.
		NS_CUDA_CALLABLE static constexpr bool is_always_unique() noexcept { return true; }

		//!	@brief		Only packed layouts guarantee that every offset is used.
		NS_CUDA_CALLABLE static constexpr bool is_always_exhaustive() noexcept { return !has_explicit_strides; }

		//!	@brief		Every dimension has a constant stride.
		NS_CUDA_CALLABLE static constexpr bool is_always_strided() noexcept { return true; }

		//!	@brief		Returns whether the mapping is one-to-one.
		NS_CUDA_CALLABLE constexpr bool is_unique() const noexcept { return true; }

		//!	@brief		Returns whether each dimension has a constant stride.
		NS_CUDA_CALLABLE constexpr bool is_strided() const noexcept { return true; }

		//!	@brief		Returns whether the mapping covers every offset in the required span.
		NS_CUDA_CALLABLE constexpr bool is_exhaustive() const noexcept
		{
			if constexpr (has_explicit_strides)
			{
				index_type size = 1;

				for (rank_type i = 0; i != Shape::rank(); ++i)
				{
					size *= extents().extent(i);
				}

				return size == required_span_size();
			}
			else
				return true;
		}

		//!	@brief		Compares the shape and per-dimension strides of two mappings.
		template<typename OtherShape, typename OtherLayout> NS_CUDA_CALLABLE constexpr bool operator==(const LayoutMapping<OtherShape, OtherLayout> & rhs) const noexcept
			requires(Shape::rank() == OtherShape::rank())
		{
			if (extents() != rhs.extents())
				return false;

			if constexpr (Shape::rank() > 0)
			{
				for (rank_type i = 0; i != Shape::rank(); ++i)
				{
					if (static_cast<size_t>(stride(i)) != static_cast<size_t>(rhs.stride(i)))
					{
						return false;
					}
				}
			}

			return true;
		}

	private:

		//!	@brief		Copies the stride values so the mapping never borrows the stride array.
		template<typename Stride> NS_CUDA_CALLABLE constexpr void assign(const Stride * strides) noexcept
		{
			if constexpr (Shape::rank() > 0)
			{
				for (rank_type i = 0; i != Shape::rank(); ++i)
				{
					this->strides_.values_[i] = static_cast<index_type>(strides[i]);
				}
			}
		}
	};
}

namespace NS_NAMESPACE::dev
{
	/*****************************************************************************
	************************    DefaultAccessor<Type>    *************************
	*****************************************************************************/

	/**
	 *	@brief		Accesses elements through a raw pointer using offsets in elements.
	 *	@tparam		Type - Element type, including any const or volatile qualification.
	 */
	template<typename Type> struct DefaultAccessor
	{
		using reference = Type &;
		using element_type = Type;
		using data_handle_type = Type *;
		using offset_policy = DefaultAccessor;

		//!	@brief		Constructs a stateless pointer accessor.
		constexpr DefaultAccessor() noexcept = default;

		//!	@brief		Allows qualification conversions that preserve the element stride.
		template<typename Other> NS_CUDA_CALLABLE constexpr DefaultAccessor(DefaultAccessor<Other>) noexcept requires(std::is_convertible_v<Other(*)[], Type(*)[]>) {}

		//!	@brief		Returns a data handle advanced by `i` elements.
		NS_CUDA_CALLABLE constexpr data_handle_type offset(data_handle_type data, size_t i) const noexcept { return data + i; }

		//!	@brief		Returns the element at offset `i` from the data handle.
		NS_CUDA_CALLABLE constexpr reference access(data_handle_type data, size_t i) const noexcept { return data[i]; }
	};

	/*****************************************************************************
	****************    MDSpan<Type, Shape, Layout, Accessor>    *****************
	*****************************************************************************/

	/**
	 *	@brief		A non-owning multidimensional view of device-accessible storage.
	 *	@tparam		Type - Element type. Use `const Type` for read-only access.
	 *	@tparam		Shape - An `Extents` or `DExtents` specialization.
	 *	@tparam		Layout - Policy mapping indices to offsets, row-major by default.
	 *	@tparam		Accessor - Policy accessing an element at a mapped offset.
	 *
	 *	@note		Use `view(i, j)` in C++20. The default layout stores the last
	 *				dimension contiguously. A const view object still refers to the
	 *				same elements and preserves their original qualification.
	 *	@warning	The storage must cover `mapping().required_span_size()` elements
	 *				and remain accessible until all uses, including kernels, complete.
	 *	@code
	 *				int data[6]{};
	 *				MDSpan<int, Extents<size_t, dynamic_extent, 3>> rows(data, 2);
	 *				rows(1, 2) = 7;		// Writes data[5].
	 *				MDSpan<const int, DExtents<size_t, 2>> input = rows;
	 *	@endcode
	 */
	template<typename Type, typename Shape, typename Layout = LayoutRight, typename Accessor = DefaultAccessor<Type>> class MDSpan
	{
		static constexpr bool can_map_extents = std::is_constructible_v<typename Layout::template mapping<Shape>, Shape> && std::is_default_constructible_v<Accessor>;

		template<typename SubShape, typename... Sizes> static constexpr bool can_subspan = Shape::rank() == SubShape::rank() && Layout::template mapping<Shape>::is_always_strided() &&
			(sizeof...(Sizes) <= SubShape::rank_dynamic() || sizeof...(Sizes) == SubShape::rank()) && (std::is_convertible_v<Sizes, size_t> && ...);

	public:	// Type definitions.

		using element_type = Type;
		using layout_type = Layout;
		using extents_type = Shape;
		using accessor_type = Accessor;
		using value_type = std::remove_cv_t<Type>;
		using size_type = typename Shape::size_type;
		using rank_type = typename Shape::rank_type;
		using index_type = typename Shape::index_type;
		using reference = typename Accessor::reference;
		using mapping_type = typename Layout::template mapping<Shape>;
		using data_handle_type = typename Accessor::data_handle_type;

	public:	// Constructors.

		//!	@brief		Constructs an empty view by setting the dynamic extents to zero.
		constexpr MDSpan() noexcept requires(Shape::rank_dynamic() > 0) = default;

		/**
		 *	@brief		Constructs a view from a data handle and individual sizes.
		 *	@param[in]	data - Handle to the first element.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in dimension order.
		 *	@note		A fully static shape needs only the data handle.
		 */
		template<typename... Sizes> NS_CUDA_CALLABLE explicit constexpr MDSpan(data_handle_type data, Sizes... sizes) noexcept
			requires((sizeof...(Sizes) == Shape::rank_dynamic() || sizeof...(Sizes) == Shape::rank()) && (std::is_convertible_v<Sizes, index_type> && ...) &&
				can_map_extents) : MDSpan(data, Shape(sizes...)) {}

		//!	@brief		Constructs a view from a data handle and a fixed array of sizes.
		template<typename Size, size_t N> NS_CUDA_CALLABLE explicit(N != Shape::rank_dynamic()) constexpr MDSpan(data_handle_type data, const Size (&sizes)[N]) noexcept
			requires(std::is_constructible_v<Shape, const Size (&)[N]> && can_map_extents) : MDSpan(data, Shape(sizes)) {}

		//!	@brief		Constructs a view from a data handle and a device span of sizes.
		template<typename Size, size_t N> NS_CUDA_CALLABLE explicit(N != Shape::rank_dynamic()) constexpr MDSpan(data_handle_type data, Span<Size, N> sizes) noexcept
			requires(std::is_constructible_v<Shape, Span<Size, N>> && can_map_extents) : MDSpan(data, Shape(sizes)) {}

		//!	@brief		Constructs a view over the given shape using the default accessor.
		NS_CUDA_CALLABLE constexpr MDSpan(data_handle_type data, const extents_type & extents) noexcept
			requires(can_map_extents) : data_(data), mapping_(extents), accessor_() {}

		//!	@brief		Constructs a view with an explicit mapping and the default accessor.
		NS_CUDA_CALLABLE constexpr MDSpan(data_handle_type data, const mapping_type & mapping) noexcept
			requires(std::is_default_constructible_v<Accessor>) : data_(data), mapping_(mapping), accessor_() {}

		/**
		 *	@brief		Constructs a view with a custom accessor.
		 *	@param[in]	data - Data handle interpreted by the accessor.
		 *	@param[in]	mapping - Mapping from indices to element offsets.
		 *	@param[in]	accessor - Object providing access to the mapped elements.
		 */
		NS_CUDA_CALLABLE constexpr MDSpan(data_handle_type data, const mapping_type & mapping, const accessor_type & accessor) noexcept :
			data_(data), mapping_(mapping), accessor_(accessor) {}

		/**
		 *	@brief		Converts a compatible view without copying its elements.
		 *	@param[in]	rhs - Source view, including its mapping and accessor state.
		 */
		template<typename Other, typename OtherShape, typename OtherLayout, typename OtherAccessor> NS_CUDA_CALLABLE
		explicit(!std::is_convertible_v<typename OtherLayout::template mapping<OtherShape>, mapping_type> || !std::is_convertible_v<OtherAccessor, Accessor>)
		constexpr MDSpan(const MDSpan<Other, OtherShape, OtherLayout, OtherAccessor> & rhs) noexcept requires(std::is_constructible_v<mapping_type, typename OtherLayout::template mapping<OtherShape>> &&
				std::is_constructible_v<Accessor, OtherAccessor> && std::is_convertible_v<typename OtherAccessor::data_handle_type, data_handle_type>) :
			data_(rhs.data_handle()), mapping_(rhs.mapping()), accessor_(rhs.accessor()) {}

	public:	// Observers.

		//!	@brief		Returns the number of dimensions.
		NS_CUDA_CALLABLE static constexpr rank_type rank() noexcept { return Shape::rank(); }

		//!	@brief		Returns the number of runtime extents.
		NS_CUDA_CALLABLE static constexpr rank_type rank_dynamic() noexcept { return Shape::rank_dynamic(); }

		//!	@brief		Returns the fixed size of dimension `dim`, or `dynamic_extent`.
		NS_CUDA_CALLABLE static constexpr size_t static_extent(rank_type dim) noexcept { return Shape::static_extent(dim); }

		//!	@brief		Returns the size of dimension `dim`.
		NS_CUDA_CALLABLE constexpr index_type extent(rank_type dim) const noexcept { return extents().extent(dim); }

		//!	@brief		Returns the shape held by the mapping.
		NS_CUDA_CALLABLE constexpr const extents_type & extents() const noexcept { return mapping_.extents(); }

		//!	@brief		Returns the handle to the underlying storage.
		NS_CUDA_CALLABLE constexpr const data_handle_type & data_handle() const noexcept { return data_; }

		//!	@brief		Returns the accessor used to interpret the data handle.
		NS_CUDA_CALLABLE constexpr const accessor_type & accessor() const noexcept { return accessor_; }

		//!	@brief		Returns the mapping from indices to offsets.
		NS_CUDA_CALLABLE constexpr const mapping_type & mapping() const noexcept { return mapping_; }

		/**
		 *	@brief		Returns the logical element count, excluding padding.
		 *	@note		A rank-zero scalar has one element.
		 */
		NS_CUDA_CALLABLE constexpr size_type size() const noexcept
		{
			size_type count = 1;

			for (rank_type i = 0; i != rank(); ++i)
			{
				count *= static_cast<size_type>(extent(i));
			}

			return count;
		}

		//!	@brief		Returns whether any dimension has size zero.
		NS_CUDA_CALLABLE constexpr bool empty() const noexcept { return size() == 0; }

		//!	@brief		Returns whether the layout guarantees distinct offsets for distinct indices.
		NS_CUDA_CALLABLE static constexpr bool is_always_unique() noexcept { return mapping_type::is_always_unique(); }

		//!	@brief		Returns whether the layout guarantees that all offsets are used.
		NS_CUDA_CALLABLE static constexpr bool is_always_exhaustive() noexcept { return mapping_type::is_always_exhaustive(); }

		//!	@brief		Returns whether the layout guarantees a constant stride per dimension.
		NS_CUDA_CALLABLE static constexpr bool is_always_strided() noexcept { return mapping_type::is_always_strided(); }

		//!	@brief		Returns the offset increment for a unit step in dimension `dim`.
		NS_CUDA_CALLABLE constexpr index_type stride(rank_type dim) const noexcept requires(Shape::rank() > 0 && mapping_type::is_always_strided()) { return mapping_.stride(dim); }

		//!	@brief		Returns whether all offsets in the required span are used.
		NS_CUDA_CALLABLE constexpr bool is_exhaustive() const noexcept { return mapping_.is_exhaustive(); }

		//!	@brief		Returns whether each dimension has a constant stride.
		NS_CUDA_CALLABLE constexpr bool is_strided() const noexcept { return mapping_.is_strided(); }

		//!	@brief		Returns whether distinct indices map to distinct offsets.
		NS_CUDA_CALLABLE constexpr bool is_unique() const noexcept { return mapping_.is_unique(); }

	public:	// Element access.

		/**
		 *	@brief		Returns the element at the given multidimensional index.
		 *	@param[in]	indices - One index in `[0, extent(dim))` for each dimension.
		 *	@note		Call `view()` to access a rank-zero scalar.
		 */
		template<typename... Indices> NS_CUDA_CALLABLE constexpr reference operator()(Indices... indices) const noexcept
			requires(sizeof...(Indices) == rank() && (std::is_convertible_v<Indices, index_type> && ...))
		{
			return accessor_.access(data_, static_cast<size_t>(mapping_(static_cast<index_type>(indices)...)));
		}

	#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202110L

		//!	@brief		Supports multidimensional subscripts when the compiler provides C++23 indexing.
		template<typename... Indices> NS_CUDA_CALLABLE constexpr reference operator[](Indices... indices) const noexcept
			requires(sizeof...(Indices) == rank() && (std::is_convertible_v<Indices, index_type> && ...)) { return (*this)(indices...); }

	#else

		//!	@brief		Returns the element at the given index of a one-dimensional view.
		NS_CUDA_CALLABLE constexpr reference operator[](index_type index) const noexcept requires(Shape::rank() == 1) { return (*this)(index); }

	#endif

		//!	@brief		Returns the element indexed by a fixed-size array of coordinates.
		template<typename Index, size_t N> NS_CUDA_CALLABLE constexpr reference operator[](const Index (&indices)[N]) const noexcept
			requires(N == rank() && std::is_convertible_v<Index, index_type>)
		{
			return access(indices, std::make_index_sequence<N>());
		}

		//!	@brief		Returns the element indexed by a device span of coordinates.
		template<typename Index> NS_CUDA_CALLABLE constexpr reference operator[](Span<Index, rank()> indices) const noexcept
			requires(std::is_convertible_v<Index, index_type>)
		{
			return access(indices.data(), std::make_index_sequence<rank()>());
		}

	public:	// Subviews.

		/**
		 *	@brief		Returns a strided rectangle starting at `(x, y)`, indexed as `(y, x)`.
		 *	@tparam		Width - Elements per row, or `dynamic_extent`.
		 *	@tparam		Height - Number of rows, or `dynamic_extent`.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in width, height order.
		 *	@note		Omitted dynamic sizes and `dynamic_extent` extend to the corresponding edge.
		 *				The rectangle must lie within this view.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent, typename... Sizes>
		NS_CUDA_CALLABLE constexpr auto subspan(size_t x, size_t y, Sizes... sizes) const noexcept requires(can_subspan<Extents<index_type, Height, Width>, Sizes...>)
		{
			return make_subspan<Extents<index_type, Height, Width>>({ x, y }, sizes...);
		}

		/**
		 *	@brief		Returns a strided box starting at `(x, y, z)`, indexed as `(z, y, x)`.
		 *	@tparam		Width - Elements per row, or `dynamic_extent`.
		 *	@tparam		Height - Rows per plane, or `dynamic_extent`.
		 *	@tparam		Depth - Number of planes, or `dynamic_extent`.
		 *	@param[in]	sizes - Dynamic sizes or all sizes in width, height, depth order.
		 *	@note		Omitted dynamic sizes and `dynamic_extent` extend to the corresponding edge.
		 *				The box must lie within this view.
		 */
		template<size_t Width = dynamic_extent, size_t Height = dynamic_extent, size_t Depth = dynamic_extent, typename... Sizes>
		NS_CUDA_CALLABLE constexpr auto subspan(size_t x, size_t y, size_t z, Sizes... sizes) const noexcept requires(can_subspan<Extents<index_type, Depth, Height, Width>, Sizes...>)
		{
			return make_subspan<Extents<index_type, Depth, Height, Width>>({ x, y, z }, sizes...);
		}

	private:

		//!	@brief		Maps sizes supplied from x outwards to the parent's index order and strides.
		template<typename SubShape, typename... Sizes>
		NS_CUDA_CALLABLE constexpr auto make_subspan(const size_t (&origin)[SubShape::rank()], Sizes... sizes) const noexcept
		{
			using View = MDSpan<Type, SubShape, LayoutStride, Accessor>;

			const size_t counts[SubShape::rank()] = { static_cast<size_t>(sizes)... };
			index_type extents[SubShape::rank()];
			index_type strides[SubShape::rank()];
			rank_type slot = 0;
			size_t offset = 0;
			bool at_end = false;

			for (rank_type i = 0; i < rank(); ++i)
			{
				const rank_type dim = rank() - 1 - i;
				const size_t length = static_cast<size_t>(extent(dim));
				size_t count = SubShape::static_extent(dim);

				if (count == dynamic_extent)
				{
					if constexpr (sizeof...(Sizes) == rank())
						count = counts[i];
					else if (slot != sizeof...(Sizes))
						count = counts[slot++];
				}

				extents[dim] = static_cast<index_type>(count == dynamic_extent ? length - origin[i] : count);
				strides[dim] = stride(dim);
				offset += origin[i] * static_cast<size_t>(strides[dim]);
				at_end |= origin[i] == length;
			}

			const typename View::mapping_type mapping(SubShape(extents), strides);

			// Empty regions starting on an outer edge use the parent's end pointer.
			if (at_end)
				offset = static_cast<size_t>(mapping_.required_span_size());

			if constexpr (std::is_pointer_v<data_handle_type>)
			{
				if (data_ == nullptr)
					return View(data_, mapping, accessor_);
			}

			return View(accessor_.offset(data_, offset), mapping, accessor_);
		}

		//!	@brief		Expands a coordinate sequence into the mapping's index arguments.
		template<typename Index, size_t... I> NS_CUDA_CALLABLE constexpr reference access(const Index * indices, std::index_sequence<I...>) const noexcept
		{
			return (*this)(indices[I]...);
		}

		data_handle_type						data_{};
		NS_NO_UNIQUE_ADDRESS mapping_type		mapping_{};
		NS_NO_UNIQUE_ADDRESS accessor_type		accessor_;
	};

	/*****************************************************************************
	***************************    Deduction Guides    ***************************
	*****************************************************************************/

	//!	@brief		Deduces a scalar view from a pointer without sizes.
	template<typename Pointer> requires(std::is_pointer_v<std::remove_reference_t<Pointer>>)
	MDSpan(Pointer &&) -> MDSpan<std::remove_pointer_t<std::remove_reference_t<Pointer>>, Extents<size_t>>;

	//!	@brief		Preserves the static extent of a one-dimensional array.
	template<typename Type, size_t N> MDSpan(Type (&)[N]) -> MDSpan<Type, Extents<size_t, N>>;

	//!	@brief		Deduces one dynamic dimension per size.
	template<typename Type, typename... Sizes> requires(sizeof...(Sizes) > 0 && (std::is_convertible_v<Sizes, size_t> && ...))
	MDSpan(Type *, Sizes...) -> MDSpan<Type, DExtents<size_t, sizeof...(Sizes)>>;

	//!	@brief		Deduces the rank from the size array.
	template<typename Type, typename Size, size_t N> MDSpan(Type *, const Size (&)[N]) -> MDSpan<Type, DExtents<size_t, N>>;

	//!	@brief		Deduces the rank from a fixed-extent device span of sizes.
	template<typename Type, typename Size, size_t N> requires(N != dynamic_extent) MDSpan(Type *, Span<Size, N>) -> MDSpan<Type, DExtents<size_t, N>>;

	//!	@brief		Preserves the index type and static dimensions of an existing shape.
	template<typename Type, typename IndexType, size_t... Values> MDSpan(Type *, const Extents<IndexType, Values...> &) -> MDSpan<Type, Extents<IndexType, Values...>>;

	//!	@brief		Deduces the shape and layout from a mapping.
	template<typename Type, typename Mapping> MDSpan(Type *, const Mapping &) -> MDSpan<Type, typename Mapping::extents_type, typename Mapping::layout_type>;

	//!	@brief		Deduces the element type from a custom accessor.
	template<typename Mapping, typename Accessor> MDSpan(typename Accessor::data_handle_type, const Mapping &, const Accessor &)
		-> MDSpan<typename Accessor::element_type, typename Mapping::extents_type, typename Mapping::layout_type, Accessor>;
}

namespace NS_NAMESPACE::detail
{
	/*****************************************************************************
	*******************    PackedSpanBase<Type, Values...>    ********************
	*****************************************************************************/

	/**
	 *	@brief		Stores each dynamic dimension of a 2D or 3D span in 32 bits.
	 *	@tparam		Values - Extents in row-major index order.
	 *	@note		The product of the dimensions can exceed the range of `uint32_t`.
	 *				The mapping uses `size_t` for strides and offsets.
	 */
	template<size_t... Values> struct PackedExtents : dev::Extents<uint32_t, Values...>
	{
		static_assert(((Values == dynamic_extent || Values <= UINT32_MAX) && ...), "Packed span dimensions must fit in uint32_t");

		using _Base = dev::Extents<uint32_t, Values...>;
		using index_type = size_t;
		using size_type = size_t;

		//!	@brief		Constructs the compact shape in dimension order.
		using _Base::_Base;

		//!	@brief		Widens an extent before it participates in offset calculations.
		NS_CUDA_CALLABLE constexpr index_type extent(size_t dim) const noexcept { return _Base::extent(dim); }
	};

	/**
	 *	@brief		Adapts a packed row-major view to the device span interface.
	 *	@tparam		Type - Element type, including any const qualification.
	 *	@tparam		Values - Extents in row-major index order.
	 *	@note		The base view stores the handle and shape. Its last dimension
	 *				is the width, irrespective of the number of dimensions.
	 */
	template<typename Type, size_t... Values> struct PackedSpanBase : dev::MDSpan<Type, PackedExtents<Values...>>
	{
		using _Span = dev::MDSpan<Type, PackedExtents<Values...>>;

		static constexpr size_t Rank = sizeof...(Values);
		static constexpr size_t static_width = _Span::static_extent(Rank - 1);
		static constexpr size_t static_height = _Span::static_extent(Rank - 2);

		//!	@brief		Constructs the underlying view in dimension order.
		using _Span::_Span;

		//!	@brief		Returns the address of the first element.
		NS_CUDA_CALLABLE constexpr Type * data() const noexcept { return this->data_handle(); }

		//!	@brief		Tests the pointer even when a shape was supplied for a null handle.
		NS_CUDA_CALLABLE constexpr bool empty() const noexcept { return data() == nullptr; }

		//!	@brief		Returns the number of elements in a row.
		NS_CUDA_CALLABLE constexpr uint32_t width() const noexcept { return static_cast<uint32_t>(this->extent(Rank - 1)); }

		//!	@brief		Returns the number of rows in a plane.
		NS_CUDA_CALLABLE constexpr uint32_t height() const noexcept { return static_cast<uint32_t>(this->extent(Rank - 2)); }

		//!	@brief		Returns the byte distance between consecutive rows.
		NS_CUDA_CALLABLE constexpr size_t pitch() const noexcept { return sizeof(Type) * width(); }

		//!	@brief		Returns the total storage size in bytes.
		NS_CUDA_CALLABLE constexpr size_t size_bytes() const noexcept { return this->size() * sizeof(Type); }

		//!	@brief		Returns the byte count used by packed array and image transfers.
		NS_CUDA_CALLABLE constexpr size_t bytes() const noexcept { return size_bytes(); }

	protected:

		/**
		 *	@brief		Returns the first element of a row or plane.
		 *	@param[in]	index - Index along the outermost dimension.
		 *	@note		Each chained subscript advances by the leading stride of its view.
		 */
		NS_CUDA_CALLABLE constexpr Type * subscript(size_t index) const noexcept
		{
			NS_ASSERT((data() != nullptr) && (index < this->extent(0)));

		#ifdef NS_CUDA_MEMORY_CHECK
			if (data() == nullptr || index >= this->extent(0))
			{
				printf("Invalid %dD device span access: data = %p, extent = %llu, index = %llu.\n",
					int(Rank), static_cast<const void*>(data()), static_cast<unsigned long long>(this->extent(0)), static_cast<unsigned long long>(index));

			#ifdef __CUDA_ARCH__
				__trap();
			#endif
			}
		#endif

			return this->accessor().offset(data(), index * this->stride(0));
		}
	};
}

namespace NS_NAMESPACE::dev
{
	/*****************************************************************************
	*********************    Span2D<Type, Width, Height>    **********************
	*****************************************************************************/

	/**
	 *	@brief		A non-owning 2D device span backed by a packed `MDSpan`.
	 *	@tparam		Type - Element type. Use `const Type` for read-only access.
	 *	@tparam		Width - Elements per row, or `dynamic_extent`.
	 *	@tparam		Height - Number of rows, or `dynamic_extent`.
	 *	@note		Pass all sizes or just the dynamic ones in `(width, height)` order.
	 *				Sizes must fit in `uint32_t` and agree with the static extents.
	 *				Indices and `static_extent(dim)` use `(y, x)` order.
	 */
	template<typename Type, size_t Width, size_t Height> class Span2D : public detail::PackedSpanBase<Type, Height, Width>
	{
		using _Base = detail::PackedSpanBase<Type, Height, Width>;
		using _Shape = Extents<size_t, Height, Width>;

	public:	// Constructors.

		//!	@brief		Constructs an empty span with zero dynamic extents.
		constexpr Span2D() noexcept requires(_Base::rank_dynamic() > 0) = default;

		//!	@brief		Allows construction and assignment from `nullptr`.
		NS_CUDA_CALLABLE constexpr Span2D(std::nullptr_t) noexcept : _Base(nullptr, typename _Base::extents_type()) {}

		//!	@brief		Views an allocation with a fully static shape.
		NS_CUDA_CALLABLE explicit constexpr Span2D(Type * data) noexcept requires(_Base::rank_dynamic() == 0) : _Base(data) {}

		//!	@brief		Supplies the only dynamic dimension.
		NS_CUDA_CALLABLE constexpr Span2D(Type * data, uint32_t size) noexcept requires(_Base::rank_dynamic() == 1) : _Base(data, size) {}

		//!	@brief		Views a packed 2D allocation without taking ownership.
		NS_CUDA_CALLABLE constexpr Span2D(Type * data, uint32_t width, uint32_t height) noexcept : _Base(data, height, width) {}

		//!	@brief		Borrows the storage and current shape of a writable 2D array.
		explicit(_Base::rank_dynamic() != 2) Span2D(Array2D<Type> & arr) noexcept : Span2D(arr.data(), arr.width(), arr.height()) {}

		//!	@brief		Borrows a 2D array for read-only access.
		explicit(_Base::rank_dynamic() != 2) Span2D(const Array2D<std::remove_const_t<Type>> & arr) noexcept
			requires(std::is_const_v<Type>) : Span2D(arr.data(), arr.width(), arr.height()) {}

		//!	@brief		Views a compatible packed 2D span, preserving the element qualifications.
		template<typename Other, typename Shape> NS_CUDA_CALLABLE explicit(!std::is_convertible_v<Shape, _Shape>)
		constexpr Span2D(const MDSpan<Other, Shape> & rhs) noexcept requires(Shape::rank() == 2 && std::is_constructible_v<_Shape, Shape> && std::is_convertible_v<Other(*)[], Type(*)[]>) :
			_Base(rhs.data_handle(), rhs.extent(0), rhs.extent(1)) {}

		//!	@brief		Views a 1D span as a single row.
		template<typename Other, size_t Extent> NS_CUDA_CALLABLE explicit constexpr Span2D(Span<Other, Extent> rhs) noexcept
			requires(std::is_convertible_v<Other(*)[], Type(*)[]> && std::is_constructible_v<_Shape, Extents<size_t, 1, Extent>>) :
			_Base(rhs.data(), 1, static_cast<uint32_t>(rhs.size())) {}

		//!	@brief		Stacks the planes of a 3D span along the row dimension.
		//!	@note		The combined row count must fit in `uint32_t`.
		template<typename Other, size_t W, size_t H, size_t D> NS_CUDA_CALLABLE explicit constexpr Span2D(const Span3D<Other, W, H, D> & rhs) noexcept
			requires(std::is_convertible_v<Other(*)[], Type(*)[]> && detail::compatible_extent<Width, W> && detail::compatible_extent<Height, H, D>) :
			Span2D(rhs.data(), rhs.width(), static_cast<uint32_t>(rhs.extent(0) * rhs.extent(1))) {}

	public:	// Element access.

		using _Base::operator[];

		//!	@brief		Returns a view of row \p y.
		NS_CUDA_CALLABLE constexpr Span<Type, Width> operator[](size_t y) const noexcept
		{
			return Span<Type, Width>(this->subscript(y), this->width());
		}
	};

	/*****************************************************************************
	******************    Span3D<Type, Width, Height, Depth>    ******************
	*****************************************************************************/

	/**
	 *	@brief		A non-owning 3D device span backed by a packed `MDSpan`.
	 *	@tparam		Type - Element type. Use `const Type` for read-only access.
	 *	@tparam		Width - Elements per row, or `dynamic_extent`.
	 *	@tparam		Height - Rows per plane, or `dynamic_extent`.
	 *	@tparam		Depth - Number of planes, or `dynamic_extent`.
	 *	@note		Pass all sizes or just the dynamic ones in `(width, height, depth)` order.
	 *				Sizes must fit in `uint32_t` and agree with the static extents.
	 *				Indices and `static_extent(dim)` use `(z, y, x)` order.
	 */
	template<typename Type, size_t Width, size_t Height, size_t Depth> class Span3D : public detail::PackedSpanBase<Type, Depth, Height, Width>
	{
		using _Base = detail::PackedSpanBase<Type, Depth, Height, Width>;
		using _Shape = Extents<size_t, Depth, Height, Width>;

	public:	// Constructors.

		//!	@brief		Constructs an empty span with zero dynamic extents.
		constexpr Span3D() noexcept requires(_Base::rank_dynamic() > 0) = default;

		//!	@brief		Allows construction and assignment from `nullptr`.
		NS_CUDA_CALLABLE constexpr Span3D(std::nullptr_t) noexcept : _Base(nullptr, typename _Base::extents_type()) {}

		//!	@brief		Views an allocation with a fully static shape.
		NS_CUDA_CALLABLE explicit constexpr Span3D(Type * data) noexcept requires(_Base::rank_dynamic() == 0) : _Base(data) {}

		//!	@brief		Supplies the only dynamic dimension.
		NS_CUDA_CALLABLE constexpr Span3D(Type * data, uint32_t size) noexcept requires(_Base::rank_dynamic() == 1) : _Base(data, size) {}

		//!	@brief		Supplies the two dynamic dimensions in width, height, depth order.
		NS_CUDA_CALLABLE constexpr Span3D(Type * data, uint32_t first, uint32_t second) noexcept requires(_Base::rank_dynamic() == 2) : _Base(data, second, first) {}

		//!	@brief		Views a packed 3D allocation without taking ownership.
		NS_CUDA_CALLABLE constexpr Span3D(Type * data, uint32_t width, uint32_t height, uint32_t depth) noexcept : _Base(data, depth, height, width) {}

		//!	@brief		Borrows the storage and current shape of a writable 3D array.
		explicit(_Base::rank_dynamic() != 3) Span3D(Array3D<Type> & arr) noexcept : Span3D(arr.data(), arr.width(), arr.height(), arr.depth()) {}

		//!	@brief		Borrows a 3D array for read-only access.
		explicit(_Base::rank_dynamic() != 3) Span3D(const Array3D<std::remove_const_t<Type>> & arr) noexcept
			requires(std::is_const_v<Type>) : Span3D(arr.data(), arr.width(), arr.height(), arr.depth()) {}

		//!	@brief		Views a compatible packed 3D span, preserving the element qualifications.
		template<typename Other, typename Shape> NS_CUDA_CALLABLE explicit(!std::is_convertible_v<Shape, _Shape>)
		constexpr Span3D(const MDSpan<Other, Shape> & rhs) noexcept requires(Shape::rank() == 3 && std::is_constructible_v<_Shape, Shape> && std::is_convertible_v<Other(*)[], Type(*)[]>) :
			_Base(rhs.data_handle(), rhs.extent(0), rhs.extent(1), rhs.extent(2)) {}

		//!	@brief		Views a 1D span as a single row in one plane.
		template<typename Other, size_t Extent> NS_CUDA_CALLABLE explicit constexpr Span3D(Span<Other, Extent> rhs) noexcept
			requires(std::is_convertible_v<Other(*)[], Type(*)[]> && std::is_constructible_v<_Shape, Extents<size_t, 1, 1, Extent>>) :
			_Base(rhs.data(), 1, 1, static_cast<uint32_t>(rhs.size())) {}

		//!	@brief		Views a 2D span as a single plane.
		template<typename Other, size_t W, size_t H> NS_CUDA_CALLABLE explicit constexpr Span3D(const Span2D<Other, W, H> & rhs) noexcept
			requires(std::is_convertible_v<Other(*)[], Type(*)[]> && std::is_constructible_v<_Shape, Extents<size_t, 1, H, W>>) :
			_Base(rhs.data(), 1, rhs.height(), rhs.width()) {}

	public:	// Observers.

		static constexpr size_t static_depth = Depth;

		//!	@brief		Returns the number of planes.
		NS_CUDA_CALLABLE constexpr uint32_t depth() const noexcept { return static_cast<uint32_t>(this->extent(0)); }

	public:	// Element access.

		using _Base::operator[];

		//!	@brief		Returns a view of plane \p z.
		NS_CUDA_CALLABLE constexpr Span2D<Type, Width, Height> operator[](size_t z) const noexcept
		{
			return Span2D<Type, Width, Height>(this->subscript(z), this->width(), this->height());
		}
	};
}

namespace NS_NAMESPACE
{
	/*****************************************************************************
	**************************    span_cast<DstType>    **************************
	*****************************************************************************/

	/**
	 *	@brief		Reinterprets a packed 2D span without changing its dimensions.
	 *	@tparam		DstType - Destination element type with matching size and alignment.
	 *	@param[in]	span - Source span. Read-only elements remain read-only.
	 */
	template<typename DstType, typename SrcType, size_t Width, size_t Height> NS_CUDA_CALLABLE
	dev::Span2D<std::conditional_t<std::is_const_v<SrcType>, const DstType, DstType>, Width, Height> span_cast(dev::Span2D<SrcType, Width, Height> span) noexcept
	{
		static_assert(is_binary_compatible_v<DstType, SrcType>, "span_cast requires binary-compatible element types");

		using Type = std::conditional_t<std::is_const_v<SrcType>, const DstType, DstType>;

		return dev::Span2D<Type, Width, Height>(reinterpret_cast<Type*>(span.data()), span.width(), span.height());
	}

	/**
	 *	@brief		Reinterprets a packed 3D span without changing its dimensions.
	 *	@tparam		DstType - Destination element type with matching size and alignment.
	 *	@param[in]	span - Source span. Read-only elements remain read-only.
	 */
	template<typename DstType, typename SrcType, size_t Width, size_t Height, size_t Depth> NS_CUDA_CALLABLE
	dev::Span3D<std::conditional_t<std::is_const_v<SrcType>, const DstType, DstType>, Width, Height, Depth> span_cast(dev::Span3D<SrcType, Width, Height, Depth> span) noexcept
	{
		static_assert(is_binary_compatible_v<DstType, SrcType>, "span_cast requires binary-compatible element types");

		using Type = std::conditional_t<std::is_const_v<SrcType>, const DstType, DstType>;

		return dev::Span3D<Type, Width, Height, Depth>(reinterpret_cast<Type*>(span.data()), span.width(), span.height(), span.depth());
	}
}
