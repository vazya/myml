import torch
import torch.nn.functional as F
import torch.nn as nn
    

def softmax(scores):
    """
    scores: tensor of shape (..., n), any number of leading axes
    returns: same shape; softmax over the last axis (each row sums to 1)
    """
    # prevent from numerical overflow
    max_value = scores.max(dim=-1, keepdim=True).values

    # TODO: if max is -inf then all is NaN
    shifted_scores = scores - max_value

    exp_scores = torch.exp(shifted_scores)
    softmax_scores = exp_scores / exp_scores.sum(dim=-1, keepdim=True)

    return softmax_scores


def attention_single_query(query, keys, values):
    """
    query:  (key_dim,)              what this position is looking for
    keys:   (num_keys, key_dim)     one key per position: "what I contain"
    values: (num_keys, value_dim)   one value per position: "what I pass on"
    returns: (value_dim,)           weighted average of the values
    """
    # Q: KD
    # K: NK x KD
    # V: NK x VD

    # Q[None]: KD -> 1 x KD
    # *: 1 x KD * NK x KD (broadcasted) -> NK x KD * NK * KD -> NK * KD
    # .sum(dim=-1): NK * KD -> NK (each key has a score now wrt to the query)
    scores = (query[None] * keys).sum(dim=-1)

    weights = softmax(scores)

    # W: NK
    # W[:, None] -> NK -> NK x 1
    # V: NK x VD
    # *: NK x 1 * NK x VD (broadcast) -> NK x VD * NK x VD -> NK * VD
    # .sum(dim=0): NK * VD -> VD (each pair of key value got weighted and contributed to final output value)
    output = (weights[:, None] * values).sum(dim=0) #, keepdim=True)

    return output


def scaled_dot_product_attention(queries, keys, values):
    """
    queries: (batch_size, num_queries, key_dim)
    keys:    (batch_size, num_keys, key_dim)
    values:  (batch_size, num_keys, value_dim)
    returns: (batch_size, num_queries, value_dim)
    """
    import math

    # Q: B x NQ x KD
    # K: B x NK x KD
    # V: B x NK x VD

    # Q: B x NQ x KD
    # K: B x NK x KD
    # K.transpose(-2, -1): B x NK x KD -> B x KD x NK
    # @: B x NQ x KD @ B x KD x NK -> B x NQ x NK (each key get a score wrt to the each query)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(queries.shape[-1]) # B x NQ x NK
    # print(f"{scores.shape=}")

    # W: B x NQ x NK
    weights = softmax(scores)
    # print(f"{weights.shape=}")
    # print(f"{values.shape=}")

    # W: B x NQ x NK
    # V: B x NK x VD

    # @: B x NQ x NK @ B x NK x VD -> B x NQ x VD (for each batch elemnt and for each query
    #   each pair of key value got weighted and contributed to final output value)
    output = weights @ values

    return output




def make_causal_mask(seq_len):
    """
    returns: (seq_len, seq_len) bool; [query, key] is True if that query may look at that key
    """
    # seq_len = S
    # torch.ones((S, S)) -> matrix of ones with shape S x S
    # tril - triangle lower -> drops everything above the diagonal
    return torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=0)


def make_padding_mask(lengths, max_len):
    """
    lengths: (batch_size,) ints, the real length of each sequence (the rest is padding)
    returns: (batch_size, 1, max_len) bool; True for real keys, False for padding
    """
    # lengths: B values with lengths
    # max_len single max sequence lenght value
    
    # [0, 1, 2, ... , max_len - 1] vector with positions
    positions = torch.arange(max_len, device=lengths.device)

    # lengths: B values with lengths
    # lengths[:, None, None] : B -> B x 1 x 1
    # positions[None, None, :] : 1 x 1 x ML
    # >: B x 1 x 1 > 1 x 1 x ML (broadcasting) -> B x 1 x ML > B x 1 x ML -> B x 1 x ML boolean mask
    padding_mask = lengths[:, None, None] > positions[None, None, :]
    return padding_mask


def masked_attention(queries, keys, values, mask=None):
    """
    queries: (batch_size, num_queries, key_dim)
    keys:    (batch_size, num_keys, key_dim)
    values:  (batch_size, num_keys, value_dim)
    mask:    None, or a bool tensor that broadcasts to (batch_size, num_queries, num_keys);
             True = may attend, False = blocked
    returns: (batch_size, num_queries, value_dim)
    """
    import math
    # queries: B x NQ x KD
    # keys: B x NK x KD
    # values: B x NK x VD
    # mask: B x 1 x NK broadcasted -> B x NQ x NK

    # queries: B x NQ x KD
    # keys: B x NK x KD
    # .transpose(-2, -1): B x NK x KD -> B x KD x NK
    # @: B x NQ x KD @ B x KD x NK -> B x NQ x NK (each key get a score wrt to the each query)
    scores = queries @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])  # B x NQ x NK
    
    if mask is not None:
        # ~mask - invert the mask
        # float("-inf") required for exp to return exact 0 instead of score
        # but it can lead to all NaNs if whole mask is Fasle
        # better use torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)  # float("-inf"))
    
    weights = softmax(scores)

    # weigths: B x NQ x NK
    # values: B x NK x VD
    # @: B x NQ x NK @ B x NK x VD -> B x NQ x VD (for each batch element and for each query
    #   each pair of key value got weighted and contributed to final output value)
    output = weights @ values
    return output



class SelfAttention(nn.Module):
    def __init__(self, model_dim, key_dim, value_dim):
        """
        model_dim: size of each token's representation (input and output)
        key_dim:   size of queries and keys
        value_dim: size of values
        """
        super().__init__()
        # create 4 nn.Linear layers (keep the default bias=True), with exactly these names:
        # self.query_projection, self.key_projection, self.value_projection, self.output_projection

        self.query_projection = nn.Linear(model_dim, key_dim, bias=True)    # Q
        self.key_projection = nn.Linear(model_dim, key_dim, bias=True)      # K
        self.value_projection = nn.Linear(model_dim, value_dim, bias=True)  # V

        self.output_projection = nn.Linear(value_dim, model_dim, bias=True)  # W_O

        # self.dk = math.sqrt(key_dim)

    def forward(self, x, mask=None):
        """
        x:    (batch_size, seq_len, model_dim)   token representations
        mask: None, or bool that broadcasts to (batch_size, seq_len, seq_len); True = may attend
        returns: (batch_size, seq_len, model_dim)
        """

        queries = self.query_projection(x)
        keys = self.key_projection(x)
        values = self.value_projection(x)

        attention_output = masked_attention(queries, keys, values, mask)
        output = self.output_projection(attention_output)

        return output


class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim, num_heads):
        """
        model_dim: size of each token's representation; must be divisible by num_heads
        num_heads: number of heads; each head works with head_dim = model_dim // num_heads
        """
        super().__init__()
        # same 4 nn.Linear layers and names as SelfAttention, each model_dim -> model_dim:
        # self.query_projection, self.key_projection, self.value_projection, self.output_projection

        assert model_dim % num_heads == 0, f"{model_dim=} should be divisible by {num_heads=}"
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = self.model_dim // self.num_heads

        self.query_projection = nn.Linear(model_dim, self.model_dim, bias=True)  # Q
        self.key_projection = nn.Linear(model_dim, self.model_dim, bias=True)    # K
        self.value_projection = nn.Linear(model_dim, self.model_dim, bias=True)  # V

        self.output_projection = nn.Linear(self.model_dim, model_dim, bias=True)  # W_O

    def forward(self, x, mask=None):
        """
        x:    (batch_size, seq_len, model_dim)
        mask: None, or bool that broadcasts to (batch_size, seq_len, seq_len); True = may attend
        returns: (batch_size, seq_len, model_dim)
        """
        # x: BS x SL x MD -> projected to MD 
        queries = self.query_projection(x)  # BS x SL x MD
        keys = self.key_projection(x)       # BS x SL x MD
        values = self.value_projection(x)   # BS x SL x MD


        # split head
        batch_size, seq_len, model_dim = x.shape
        # q,k or v: BS x SL x MD
        # .reshape(BS, SL, num_heads, head_dim): BS x SL x MD -> BS x SL x num_heads x head_dim
        # .transpose(1, 2): BS x SL x num_heads x head_dim -> BS x num_heads x SL x head_dim
        queries = queries.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(-3)
        attention_output = masked_attention(queries, keys, values, mask)  # BS x num_heads x SL x head_dim
        
        # merge heads
        # AO: BS x num_heads x SL x head_dim
        # .transpose(1, 2): BS x num_heads x SL x head_dim -> BS x SL x num_heads x head_dim
        # .reshape(BS, SL, MD): BS x SL x num_heads x head_dim -> BS x SL x MD
        attention_output = attention_output.transpose(1, 2).reshape(batch_size, seq_len, model_dim)
        output = self.output_projection(attention_output) # BS x SL x MD -> BS x SL x MD

        return output



if __name__ == "__main__":
    function_under_test = attention_single_query

    for num_keys in [1, 4, 7]:
        for key_dim in [3, 5]:
            for value_dim in [2, 6]:
                for query_scale in [1.0, 1000.0]:
                    test_case = dict(num_keys=num_keys, key_dim=key_dim, value_dim=value_dim, query_scale=query_scale)
                    print(f"Testing {test_case=} ...")

                    query = torch.randn(key_dim, dtype=torch.float64) * query_scale
                    keys = torch.randn(num_keys, key_dim, dtype=torch.float64)
                    values = torch.randn(num_keys, value_dim, dtype=torch.float64)
                    expected = F.scaled_dot_product_attention(query[None, :], keys, values, scale=1.0)[0]

                    result = function_under_test(query, keys, values)

                    assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
                    assert not torch.isnan(result).any(), (test_case, "result contains NaN")
                    assert torch.allclose(result, expected), test_case
                    print("... Ok, passed!")

    print("All tests passed!")
