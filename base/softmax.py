import torch


def softmax(scores):
    """
    scores: tensor of shape (..., n), any number of leading axes
    returns: same shape; softmax over the last axis (each row sums to 1)
    """
    # prevent from numerical overflow
    max_value = scores.max(dim=-1, keepdim=True).values

    # NOTE: if max is -inf or inf then all is NaN
    shifted_scores = scores - max_value

    exp_scores = torch.exp(shifted_scores)
    softmax_scores = exp_scores / exp_scores.sum(dim=-1, keepdim=True)

    return softmax_scores


if __name__ == "__main__":
    function_under_test = softmax

    for shape in [(5,), (2, 5), (2, 3, 5), (1, 1, 1)]:
        for scale in [1.0, 100.0, 1000.0]:
            test_case = dict(shape=shape, scale=scale)
            print(f"Testing {test_case=} ...")

            scores = torch.randn(shape, dtype=torch.float64) * scale
            scores_before = scores.clone()
            expected = torch.softmax(scores, dim=-1)

            result = function_under_test(scores)

            assert result.shape == expected.shape, (test_case, result.shape, expected.shape)
            assert not torch.isnan(result).any(), (test_case, "result contains NaN")
            assert torch.allclose(result, expected), test_case
            assert torch.equal(scores, scores_before), (test_case, "input was modified")
            print("... Ok, passed!")

    scores = torch.randn(2, 3, 5, dtype=torch.float32)
    assert function_under_test(scores).dtype == torch.float32, "float32 input should give float32 output"

    print("All tests passed!")