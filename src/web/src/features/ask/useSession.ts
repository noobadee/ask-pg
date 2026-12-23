import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback } from 'react';
import type { ApiClient } from '@/api/client';
import type { Session } from '@/api/types';

const SESSION_KEY = ['session'] as const;

/** The signed-in user's saved conversation, as the server has it. */
export function useSession(client: ApiClient) {
  const queryClient = useQueryClient();
  const query = useQuery({
    queryKey: SESSION_KEY,
    queryFn: ({ signal }) => client.getSession({ signal }),
  });

  const refresh = useCallback(
    () => queryClient.invalidateQueries({ queryKey: SESSION_KEY }),
    [queryClient],
  );

  const startNew = useMutation({
    mutationFn: () => client.deleteSession(),
    onSuccess: async () => {
      // Drop any load in flight, so it cannot bring the old turns back.
      await queryClient.cancelQueries({ queryKey: SESSION_KEY });
      queryClient.setQueryData<Session>(
        SESSION_KEY,
        (old) => old && { ...old, turns: [] },
      );
      await refresh();
    },
  });

  const turns = query.data?.turns ?? [];

  return {
    turns,
    isFull: query.data !== undefined && turns.length >= query.data.max_turns,
    loadFailed: query.isError,
    reload: query.refetch,
    refresh,
    startNew,
  };
}
