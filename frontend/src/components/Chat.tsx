import React, { useState, useRef, useEffect } from 'react';
import {
  Box,
  VStack,
  Input,
  Button,
  Text,
  useToast,
  Container,
  Heading,
  Flex,
  Spinner,
  Switch,
  FormControl,
  FormLabel,
  HStack,
  Badge,
  Tooltip,
} from '@chakra-ui/react';
import axios from 'axios';
import { generateText } from '../api/client';
import type { GenerateRequest, GenerateResponse } from '../api/client';

interface Message {
  role: 'user' | 'assistant';
  content: string;
  stats?: Omit<GenerateResponse, 'text'>;
}

const OptimizationSwitch = ({ label, isChecked, onChange, tooltip }: {
  label: string;
  isChecked: boolean;
  onChange: (e: React.ChangeEvent<HTMLInputElement>) => void;
  tooltip: string;
}) => (
  <Tooltip label={tooltip}>
    <FormControl display="flex" alignItems="center">
      <FormLabel htmlFor={label} mb="0">
        {label}
      </FormLabel>
      <Switch id={label} isChecked={isChecked} onChange={onChange} />
    </FormControl>
  </Tooltip>
);

export const Chat: React.FC = () => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [optimizations, setOptimizations] = useState({
    use_speculative: true,
    use_kv_cache: true,
    use_prompt_lookup: false,
  });
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const toast = useToast();

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim()) return;

    const prompt = input;
    setMessages(prev => [...prev, { role: 'user', content: prompt }]);
    setInput('');
    setIsLoading(true);

    try {
      const request: GenerateRequest = {
        prompt,
        max_tokens: 100,
        temperature: 0.7,
        ...optimizations,
      };

      const { text, ...stats } = await generateText(request);
      setMessages(prev => [...prev, { role: 'assistant', content: text, stats }]);
    } catch (error) {
      const detail = axios.isAxiosError(error) ? error.response?.data?.detail : undefined;
      toast({
        title: 'Error',
        description: typeof detail === 'string' ? detail : 'Failed to generate response',
        status: 'error',
        duration: 3000,
        isClosable: true,
      });
    } finally {
      setIsLoading(false);
    }
  };


  return (
    <Container maxW="container.md" h="100vh" py={4}>
      <VStack h="full" spacing={4}>
        <Heading size="lg">Mini LLM Chat</Heading>
        
        <Box w="full" p={4} borderWidth={1} borderRadius="md" bg="white">
          <VStack spacing={2} align="stretch">
            <Heading size="sm">Optimizations</Heading>
            <OptimizationSwitch
              label="Speculative Decoding"
              isChecked={optimizations.use_speculative}
              onChange={(e) => setOptimizations(prev => ({
                ...prev,
                use_speculative: e.target.checked,
                // Both guess tokens for the same check step, so only one can be on.
                use_prompt_lookup: e.target.checked ? false : prev.use_prompt_lookup,
              }))}
              tooltip="A smaller model drafts tokens and the main model checks them in one pass. Same output distribution, fewer passes of the main model."
            />
            <OptimizationSwitch
              label="KV Cache"
              isChecked={optimizations.use_kv_cache}
              onChange={(e) => setOptimizations(prev => ({ ...prev, use_kv_cache: e.target.checked }))}
              tooltip="Reuses attention keys and values from earlier tokens instead of recomputing them for every new token"
            />
            <OptimizationSwitch
              label="Prompt Lookup"
              isChecked={optimizations.use_prompt_lookup}
              onChange={(e) => setOptimizations(prev => ({
                ...prev,
                use_prompt_lookup: e.target.checked,
                use_speculative: e.target.checked ? false : prev.use_speculative,
              }))}
              tooltip="Guesses the next tokens by finding the latest words earlier in the text, then the main model checks them in one pass. No second model; helps most when the answer repeats the prompt. Turns off speculative decoding."
            />
          </VStack>
        </Box>
        
        <Box
          flex={1}
          w="full"
          overflowY="auto"
          borderWidth={1}
          borderRadius="md"
          p={4}
          bg="white"
        >
          <VStack spacing={4} align="stretch">
            {messages.map((message, index) => (
              <Box
                key={index}
                bg={message.role === 'user' ? 'blue.50' : 'gray.50'}
                p={3}
                borderRadius="md"
                alignSelf={message.role === 'user' ? 'flex-end' : 'flex-start'}
                maxW="80%"
              >
                <Text>{message.content}</Text>
                {message.stats && (
                  <Box mt={2}>
                    <HStack spacing={2} fontSize="sm" color="gray.600">
                      <Badge colorScheme="blue">
                        {message.stats.generation_time_ms}ms
                      </Badge>
                      <Badge colorScheme="green">
                        {message.stats.tokens_generated} tokens
                      </Badge>
                      {message.stats.optimization_stats.speculative_tokens_drafted > 0 && (
                        <Badge colorScheme="purple">
                          {message.stats.optimization_stats.speculative_tokens_accepted}/
                          {message.stats.optimization_stats.speculative_tokens_drafted} drafts accepted
                        </Badge>
                      )}
                      {message.stats.optimization_stats.kv_cache && (
                        <Badge colorScheme="gray">KV cache</Badge>
                      )}
                    </HStack>
                  </Box>
                )}
              </Box>
            ))}
            {isLoading && (
              <Flex justify="center">
                <Spinner />
              </Flex>
            )}
            <div ref={messagesEndRef} />
          </VStack>
        </Box>

        <form onSubmit={handleSubmit} style={{ width: '100%' }}>
          <Flex gap={2}>
            <Input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Type your message..."
              disabled={isLoading}
              bg="white"
            />
            <Button
              type="submit"
              colorScheme="blue"
              isLoading={isLoading}
              loadingText="Generating..."
            >
              Send
            </Button>
          </Flex>
        </form>
      </VStack>
    </Container>
  );
}; 