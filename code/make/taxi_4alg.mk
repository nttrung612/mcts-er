TAXI_4ALG_SOURCES = src/exp/taxi_4alg.cpp
TAXI_4ALG_OBJECTS = $(patsubst src/%.cpp, bin/src/%.o, $(TAXI_4ALG_SOURCES))
TARGET_MCTS_TAXI_4ALG = mcts-taxi-4alg

$(TAXI_4ALG_OBJECTS): src/exp/taxi_4alg.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -c -o $@ $<

$(TARGET_MCTS_TAXI_4ALG): $(COMMON_OBJECTS) $(ENV_OBJECTS) $(TAXI_4ALG_OBJECTS)
	$(CXX) $(CPPFLAGS) -o $@ $^ $(LDFLAGS)

clean: clean-taxi-4alg

clean-taxi-4alg:
	@[ -f $(TARGET_MCTS_TAXI_4ALG) ] && @rm $(TARGET_MCTS_TAXI_4ALG) > /dev/null 2> /dev/null || :

.PHONY: $(TARGET_MCTS_TAXI_4ALG) clean-taxi-4alg