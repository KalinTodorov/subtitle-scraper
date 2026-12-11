# Each vector index is bound to one embedder identity

A vector index store records the embedder identity (provider, model name, dimensions) that created it. Writing or querying with a different embedder raises an error, and switching models means creating a new index or running an explicit reindex. Vectors from different models are not comparable, and mixing them produces search results that are silently wrong instead of failing loudly.
