#include "server-xr-relation.h"
#include <cassert>
int main() {
    using namespace inkling_xr_relation;
    request initial;
    initial.named = true;
    initial.text_marker = 15;
    initial.other_frames = {16, 17, 18, 19};
    initial.hint = {21, 22, 23};
    auto named = initial;
    assert(next_hint(named) == LLAMA_TOKEN_NULL);
    observe_token(named, 15, LLAMA_TOKEN_NULL);
    assert(next_hint(named) == 21);
    observe_token(named, 21, 21);
    assert(next_hint(named) == 22);
    observe_token(named, 9, 22);
    assert(next_hint(named) == LLAMA_TOKEN_NULL);
    for (auto other : initial.other_frames) {
        auto protected_route = initial;
        observe_token(protected_route, other, LLAMA_TOKEN_NULL);
        observe_token(protected_route, 15, LLAMA_TOKEN_NULL);
        assert(next_hint(protected_route) == LLAMA_TOKEN_NULL);
        assert(protected_route.hinted == 0);
    }
}
