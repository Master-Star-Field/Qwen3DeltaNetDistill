"""Group ready requests by prompt length while serving the oldest request first."""


def select_batch(requests, batch_size, token_budget):
    def bucket(request):
        return max(2048, 1 << (len(request[0]) - 1).bit_length())

    selected, deferred = [requests[0]], []
    target = bucket(requests[0])
    maximum = len(requests[0][0]) + requests[0][1]

    for request in requests[1:]:
        candidate_maximum = max(maximum, len(request[0]) + request[1])
        fits = (
            len(selected) < batch_size and (len(selected) + 1) * candidate_maximum <= token_budget
        )

        if bucket(request) == target and fits:
            selected.append(request)
            maximum = candidate_maximum
        else:
            deferred.append(request)

    return selected, deferred
